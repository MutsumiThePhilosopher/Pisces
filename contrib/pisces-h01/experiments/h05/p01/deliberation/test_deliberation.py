"""CPU code-level tests, never G3-G5 capability evidence alone."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.core import Core, encode_history
from models.deliberation import DeliberationModel,load_deliberation
from p01_schema import event,query
from deliberation.run import check_gate,evaluate_config,Config,training_queries,training_config,snapshot
from deliberation.expand_matrix import expand
from train.foundation import sample_batch,query_batch,encode


class DeliberationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def setUp(self):
        torch.manual_seed(22)
        self.model=DeliberationModel(Core("matrix",key_dim=8,value_dim=8),hidden=16,max_ticks=16,idle_hidden=8)
        self.x=torch.tensor(np.stack([
            [event("SET",1,value=1),event("SET",2,value=0),event("LINK",1,2,0)],
            [event("SET",1,value=3),event("SET",2,value=2),event("LINK",1,2,0)],
        ]),requires_grad=True)
        self.q=torch.tensor(np.stack([query("FOLLOW",1,0,1)]*2))
    def state(self):
        return encode_history(self.model.foundation,self.x)
    def test_initial_direct_path_preserves_foundation_prediction(self):
        base=Core("matrix",key_dim=8,value_dim=8,read_hidden=16)
        m=DeliberationModel(base,hidden=16,max_ticks=16,idle_hidden=8)
        s=encode_history(base,self.x)
        before=base.readout_tensor(s,self.q)
        after=m.readout_tensor(s,self.q,0)
        self.assertTrue(m.initial_direct_copy)
        self.assertTrue(torch.allclose(before,after,atol=1e-6,rtol=1e-5))
    def test_query_direct_read_and_real_unroll(self):
        s=self.state()
        with patch.object(self.model.foundation,"read_features",wraps=self.model.foundation.read_features) as read:
            q0=self.model.begin_query(s,self.q)
            self.assertEqual(read.call_count,1) # direct 0 tick already reads M
            self.model.think(q0,0)
            self.assertEqual(read.call_count,1)
            q4=self.model.think(q0,4)
            self.assertEqual(read.call_count,5)
            self.assertEqual(q4.steps,4)
        self.assertTrue(torch.equal(q0.persistent["M"],s["M"]))
        self.assertIsNot(q0.persistent["M"],s["M"])
        self.assertFalse(torch.equal(q0.workspace,q4.workspace))
        self.assertEqual(q0.memory_account()["persistent_copy_bytes"],2*8*8*4)
        self.assertEqual(q0.memory_account()["query_workspace_bytes"],2*(44+2+16)*4)
    def test_gradient_reaches_history_and_q_recurrence(self):
        s=self.state()
        q0=self.model.begin_query(s,self.q)
        pred=self.model.readout(self.model.think(q0,4))
        F.cross_entropy(pred,torch.tensor([0,2])).backward()
        grads=[self.x.grad[:,i].norm().item() for i in range(self.x.shape[1])]
        self.assertTrue(all(v>0 for v in grads),grads)
        for layer in ("delta","ih","hh"):
            self.assertGreater(getattr(self.model.blocks[0],layer).weight.grad.norm().item(),0)
        for layer in ("K","V","Q","write_gate","forget_gate"):
            self.assertGreater(getattr(self.model.foundation,layer).weight.grad.norm().item(),0)
    def test_controls_operate_on_consumed_workspace(self):
        s=self.state();r0=self.model.begin_query(s,self.q)
        base=self.model.think(r0,4)
        frozen=self.model.think(r0,4,intervention="freeze")
        self.assertTrue(torch.equal(self.model.readout(frozen),self.model.readout(r0)))
        swapped=self.model.think(r0,4,intervention="swap",intervene_at=4)
        self.assertTrue(torch.equal(swapped.workspace,base.workspace.roll(1,0)))
        self.assertTrue(torch.allclose(self.model.readout(swapped),self.model.readout(base).roll(1,0)))
        clear=self.model.think(r0,4,intervention="clear",intervene_at=4)
        self.assertEqual(clear.workspace.abs().sum().item(),0)
        self.assertTrue(torch.equal(clear.persistent["M"],r0.persistent["M"]))
    def test_idle_elapsed_tick_independent_and_no_question(self):
        s=self.state()
        y=self.model.advance(s,16,4)
        z=self.model.advance(s,16,2)
        t=self.model.advance(s,4,4)
        self.assertFalse(torch.equal(y["M"],z["M"]))
        self.assertFalse(torch.equal(y["M"],t["M"]))
        f=self.model.advance(s,16,4,freeze=True)
        self.assertTrue(torch.equal(f["M"],s["M"]))
        self.assertTrue(torch.equal(self.model.advance(s,16,0)["M"],s["M"]))
        with self.assertRaises(TypeError):
            self.model.advance(s,16,4,q=self.q)
        F.cross_entropy(self.model.readout(self.model.begin_query(y,self.q,elapsed_active_time=16)),
                        torch.tensor([0,2])).backward()
        self.assertGreater(self.model.idle.out.weight.grad.norm().item(),0)
    def test_equal_compute_unrolled_ff_same_ops(self):
        # Assign identical weights to untied layer control only for a code-level
        # graph equivalence test; actual training uses independent block weights.
        a=self.model
        b=DeliberationModel(Core("matrix",key_dim=8,value_dim=8),hidden=16,kind="ff",max_ticks=16,idle_hidden=8)
        b.foundation.load_state_dict(a.foundation.state_dict())
        b.init_query.load_state_dict(a.init_query.state_dict())
        b.head.load_state_dict(a.head.state_dict())
        for layer in b.blocks:
            layer.load_state_dict(a.blocks[0].state_dict())
        s=self.state()
        for k in (0,1,2,4,8,16):
            self.assertEqual(a.analytical_query_linear_macs(k),b.analytical_query_linear_macs(k))
            pa=a.readout_tensor(s,self.q,k)
            pb=b.readout_tensor(s,self.q,k)
            self.assertTrue(torch.equal(pa,pb))
        self.assertNotEqual(a.resource_counts()["parameters_query"],b.resource_counts()["parameters_query"])
    def test_shallow_control_is_exactly_zero_tick(self):
        b=DeliberationModel(Core("matrix",key_dim=8,value_dim=8),hidden=16,kind="shallow")
        s=encode_history(b.foundation,self.x)
        self.assertEqual(b.readout_tensor(s,self.q,0).shape,(2,9))
        with self.assertRaises(ValueError): b.readout_tensor(s,self.q,1)
        self.assertEqual(len(b.blocks),0)
        r=evaluate_config(b,Config("F05",4),"query",start=9999,worlds=2,batch=2,nq=4,primary_k=0)
        self.assertIn("K0",r["scores"])
        self.assertNotIn("K1",r["scores"])

    def test_expand_dense_capacity_keeps_old_subspace(self):
        old=Core("matrix",key_dim=8,value_dim=8,read_hidden=16)
        new=expand(old,16,16,epsilon=.01,seed=54)
        so=encode_history(old,self.x);sn=encode_history(new,self.x)
        self.assertEqual(sn["M"].numel(),4*so["M"].numel())
        self.assertTrue(torch.equal(old.K.weight,new.K.weight[:8]))
        self.assertGreater(new.K.weight[8:].abs().sum().item(),0)
        self.assertGreater(sn["M"][:,8:].abs().sum().item(),0)
        self.assertLess((old.readout_tensor(so,self.q)-new.readout_tensor(sn,self.q)).abs().max().item(),.01)

    def test_mixed_aux_queries_after_encoding(self):
        rows,x,mask=sample_batch("train",[91,92],Config("F05",4))
        state=encode(self.model.foundation,x,mask)
        q,y,_=query_batch(rows,[220,221],4)
        qa,ya,tags=training_queries(rows,[220,221],4,2)
        self.assertEqual(qa.shape,(2,6,44))
        self.assertTrue(torch.equal(q,qa[:,:4]))
        self.assertTrue(torch.equal(y,ya[:,:4]))
        self.assertEqual([t["query_op"] for t in tags[0][-2:]],["VALUE","VALUE"])
        phases=[training_config(i,100,"staged").family for i in range(100)]
        self.assertNotIn("D03",phases[:40]);self.assertIn("D03",phases[40:])
        self.assertEqual(state["M"].shape[0],2)

    def test_numeric_intermediate_snapshot(self):
        s=self.state()
        z=self.model.readout_tensor(s,self.q,4)
        loss=F.cross_entropy(z,torch.tensor([0,2])); loss.backward()
        opt=torch.optim.AdamW(self.model.parameters(),lr=1e-3);opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);snapshot(self.model,opt,p,1,{"scope":"unit"})
            self.assertTrue((p/"latest.json").exists())
            self.assertTrue((p/"latest.optim.npz").exists())
            m=load_deliberation(p/"latest.weights.npz")
            self.assertEqual(m.kind,self.model.kind)

    def test_safe_model_and_persistent_checkpoint(self):
        s=self.state()
        orig=self.model.readout_tensor(s,self.q,4)
        with tempfile.TemporaryDirectory() as tmp:
            ck=Path(tmp)/"model.npz"
            self.model.save(ck)
            b=load_deliberation(ck)
            one={k:v[:1] for k,v in s.items()}
            restored=b.restore(b.checkpoint(one))
            self.assertTrue(torch.allclose(b.readout_tensor(restored,self.q[:1],4),orig[:1],rtol=1e-5,atol=1e-6))
            with np.load(ck,allow_pickle=False) as array:
                self.assertTrue(any(k.startswith("foundation.") for k in array.files))
                self.assertNotIn("workspace",array.files)
                self.assertNotIn("query",array.files)
    def test_failed_foundation_gate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"gate.json";ck=Path(tmp)/"weights"
            p.write_text(json.dumps({"G1":"FAIL","G2":"PASS"}))
            with self.assertRaises(ValueError):
                check_gate(p,ck)
    def test_development_eval_smoke_both_paths(self):
        for phase in ("query","idle"):
            r=evaluate_config(self.model,Config("F05",4),phase,start=9999,worlds=2,batch=2,nq=4,primary_k=4)
            self.assertFalse(r["is_confirmatory"])
            self.assertFalse(r["OS_sealed"])
            self.assertEqual(len(r["world_ids"]),2)

if __name__=="__main__":
    unittest.main(verbosity=2)
