"""Development code mechanism tests for the separate role/edge aux variant."""
import tempfile,unittest
from pathlib import Path
import sys,numpy as np,torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import Core,encode_history
from models.role_matrix import RoleMatrix
from models.deliberation_role import RoleDeliberation,load_core
from p01_schema import event,query,QUERY_DIM
from train.foundation import sample_batch,encode,Config
from deliberation.run import current_q
from deliberation.run_edge_aux import edge_questions,aux_logits
class RoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_zero_init_exact_equivalence(self):
        torch.manual_seed(8)
        old=Core("matrix",key_dim=16,value_dim=16,read_hidden=64)
        role=RoleMatrix.from_base(old)
        x=torch.tensor(np.stack([[event("SET",3,value=1),event("LINK",3,5,1),event("LINK",3,7,2)]]))
        q=torch.tensor(np.stack([query("FOLLOW",3,1,1)]))
        os=encode_history(old,x);rs=encode_history(role,x)
        self.assertTrue(torch.equal(os["M"],rs["M"]))
        self.assertTrue(torch.equal(old.readout_tensor(os,q),role.readout_tensor(rs,q)))
    def test_edge_aux_matching_questions_and_gradients(self):
        torch.manual_seed(8)
        base=Core("matrix",key_dim=16,value_dim=16,read_hidden=64)
        m=RoleDeliberation(RoleMatrix.from_base(base),hidden=64,kind="recurrent")
        rows,x,mask=sample_batch("train",[187,188],Config("F05",4))
        x.requires_grad_(True)
        s=encode(m.foundation,x,mask)
        q,yi=edge_questions(rows,[192,193],2,"identity")
        q2,yv=edge_questions(rows,[192,193],2,"value_control")
        self.assertTrue(torch.equal(q,q2))
        self.assertTrue((yi>=0).all() and (yi<16).all() and (yv<=8).all())
        r=current_q(m,s,q)
        head=nn.Linear(64+QUERY_DIM+2,17)
        l=F.cross_entropy(aux_logits(head,r,q).flatten(0,1),yi.flatten())
        l.backward()
        for attr in ("role_event_gate","role_event_add","role_query_gate","role_query_add"):
            self.assertGreater(getattr(m.foundation,attr).weight.grad.norm().item(),0)
        self.assertGreater(x.grad[:,0].norm().item(),0)
    def test_role_checkpoint_does_not_contain_edge_head(self):
        m=RoleDeliberation(RoleMatrix.from_base(Core("matrix",read_hidden=64)),hidden=64,kind="recurrent")
        x=torch.tensor(np.stack([[event("SET",3,value=1)]]));q=torch.tensor(np.stack([query("VALUE",3)]))
        o=m.readout_tensor(encode_history(m.foundation,x),q,4)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"m.npz";m.save(p)
            m2=load_core(p)
            n=m2.readout_tensor(encode_history(m2.foundation,x),q,4)
            self.assertTrue(torch.equal(o,n))
            with np.load(p,allow_pickle=False) as z:self.assertFalse(any("aux" in k for k in z.files))
if __name__=="__main__":unittest.main(verbosity=2)
