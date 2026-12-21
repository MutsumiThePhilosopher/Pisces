"""Mechanism tests only; never count as trained dynamic capacity."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import Core,encode_history
from models.context_write_matrix import from_base
from models.deliberation_context import ContextDeliberation,load_core
from p01_schema import event,query
class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        torch.manual_seed(29)
        self.base=Core("matrix",key_dim=16,value_dim=16,read_hidden=64)
        self.history=torch.tensor(np.stack([
            [event("SET",3,value=0),event("RULE_OBS",value=1,action=0)],
            [event("SET",3,value=2),event("RULE_OBS",value=3,action=0)]
        ]))
        self.transition=torch.tensor(np.stack([event("TRANSITION",3,action=0)]*2))
        self.q=torch.tensor(np.stack([query("VALUE",3)]*2))
        self.labels=torch.tensor([1,1]) # visible oracle mod4 only as external test label
    def test_zero_init_and_equal_resources(self):
        a=from_base(self.base,mode="state");b=from_base(self.base,mode="x_control")
        so=encode_history(self.base,self.history)
        sa=encode_history(a,self.history);sb=encode_history(b,self.history)
        self.assertTrue(torch.equal(sa["M"],so["M"]));self.assertTrue(torch.equal(sb["M"],so["M"]))
        self.assertTrue(torch.equal(a.observe(sa,self.transition)["M"],self.base.observe(so,self.transition)["M"]))
        self.assertEqual(a.context_resources()["context_parameters"],b.context_resources()["context_parameters"])
        self.assertEqual(a.context_resources()["extra_dense_value_candidate_read_macs"],b.context_resources()["extra_dense_value_candidate_read_macs"])
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
    def test_actual_value_candidate_depends_on_memory_only_state_mode(self):
        a=from_base(self.base,mode="state");b=from_base(self.base,mode="x_control")
        with torch.no_grad():a.context_out.weight.normal_(0,.1)
        b.load_state_dict(a.state_dict(),strict=True)
        s=encode_history(self.base,self.history)
        va=a._candidate_value(self.transition,s["M"],a._key(self.transition))
        vb=b._candidate_value(self.transition,s["M"],b._key(self.transition))
        # Same current event features, different historical matrix: x-only
        # candidate identical; state candidate differs because real M reads.
        self.assertFalse(torch.allclose(va[0],va[1]))
        self.assertTrue(torch.allclose(vb[0],vb[1],atol=1e-7,rtol=1e-6))
        av=a._candidate_value(self.transition,s["M"],a._key(self.transition),"x_control")
        self.assertTrue(torch.equal(av,vb))
        sv=a._candidate_value(self.transition,s["M"],a._key(self.transition),"swap")
        self.assertTrue(torch.allclose(sv,va.roll(1,0),atol=1e-6))
    def test_gradient_through_context_read_and_write_after_two_steps(self):
        m=from_base(self.base,mode="state")
        optimizer=torch.optim.AdamW(m.parameters(),lr=.01)
        for i in range(2):
            s=encode_history(m,self.history);s=m.observe(s,self.transition)
            z=m.readout_tensor(s,self.q);l=F.cross_entropy(z,self.labels)
            optimizer.zero_grad();l.backward()
            if i==0:self.assertGreater(m.context_out.weight.grad.norm().item(),0)
            else:
                self.assertGreater(m.context_in.weight.grad.norm().item(),0)
                for head in m.context_queries:self.assertGreater(head.weight.grad.norm().item(),0)
            optimizer.step()
    def test_numeric_checkpoint_role_and_nonrole_modes(self):
        for address in ("original","role"):
            a=from_base(self.base,mode="state",address=address)
            m=ContextDeliberation(a,hidden=64)
            s=encode_history(a,self.history);z=m.readout_tensor(s,self.q,4)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/"m.npz";m.save(p);new=load_core(p)
                ns=encode_history(new.foundation,self.history)
                self.assertTrue(torch.equal(z,new.readout_tensor(ns,self.q,4)))
                self.assertEqual(new.foundation.context_mode,"state")
if __name__=="__main__":unittest.main(verbosity=2)
