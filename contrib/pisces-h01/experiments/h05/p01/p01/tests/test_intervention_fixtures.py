"""Torch contract fixtures, NOT actual Sakana source or scientific results.
Construct minimal deterministic modules only to verify hooks bind, replace and
audit paths; they are deliberately not neural candidates, no training.
"""
from __future__ import annotations
import unittest
import torch
from torch import nn
from p01.models.upstream_interventions import (
    cmm_guard,cmm_query,cmm_history,plastic_guard,plastic_query,plastic_history,
)
from p01_schema import QUERY_DIM,EVENT_DIM

torch.set_num_threads(1)

class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen=[]
    def forward(self,x,pos):
        self.seen.append(x.detach().clone())
        # Deliberately overwrite every token and influence STM by a token read.
        # This simulates contract topology, NOT upstream attention.
        return x+1+x[:,1:2]*.125

class FakeUpdater(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_ltm_tokens=1
        self.exclude_ltm_tokens=False
        self.blocks=nn.ModuleList([FakeBlock(),FakeBlock()])
    def forward(self,stm,ltm):
        x=torch.cat((torch.zeros_like(stm[:,:1]),stm),1) if self.exclude_ltm_tokens else torch.cat((torch.zeros_like(stm[:,:1]),ltm,stm),1)
        for block in self.blocks:x=block(x,torch.zeros_like(x))
        return (x[:,1:],ltm) if self.exclude_ltm_tokens else (x[:,2:],x[:,1:2]+.25)

class FakeCMMCell(nn.Module):
    def __init__(self):
        super().__init__();self.memory_updater=FakeUpdater()

class FakeCMMCore(nn.Module):
    def __init__(self):
        super().__init__();self.cell=FakeCMMCell()
        self.query_proj=nn.Linear(QUERY_DIM,2)
        self.event_proj=nn.Linear(EVENT_DIM,2)
        self.head=nn.Linear(2,9)
    def initialize(self,batch=1):
        z=torch.zeros(batch,2);a=torch.ones(batch,2,2);b=torch.full((batch,1,2),2.)
        return z,a,b,z.clone(),z.clone(),z.clone()
    def step(self,x,state):
        z,a,b,alpha,beta,S=state
        stm=torch.stack((a[:,-1],x),1)
        stm,newb=self.cell.memory_updater(stm,b)
        z=stm[:,-1]
        return self.head(z),(z,stm,newb,alpha,beta,S)
    def observe(self,s,event):
        _,s=self.step(self.event_proj(event),s);return s

class FakePlasticLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights_fixed=nn.Parameter(torch.eye(2))
        self.beta=nn.Parameter(torch.tensor(.5))
        self.adaptive_scaling=True
        self.normalize_weights=True
        self.fixed_scale_factor=.3
        self.seen=[]
    def forward(self,x,weights_plastic=None):
        self.seen.append(None if weights_plastic is None else weights_plastic.detach().clone())
        W=self.weights_fixed.unsqueeze(0).expand(len(x),-1,-1)
        if weights_plastic is not None:
            W=W+(torch.norm(W,p="fro",dim=(-2,-1),keepdim=True)*self.beta/
                 (torch.norm(weights_plastic,p="fro",dim=(-2,-1),keepdim=True)+1e-6))*weights_plastic
        W=W/(torch.norm(W,p="fro",dim=(-2,-1),keepdim=True)+1e-6)
        return torch.bmm(x.unsqueeze(1),W).squeeze(1)

class FakePlasticCell(nn.Module):
    def __init__(self):
        super().__init__();self.synapses=FakePlasticLinear();self.d_model=2;self.plastic=True

class FakePlasticCore(nn.Module):
    def __init__(self):
        super().__init__();self.cell=FakePlasticCell()
        self.query_proj=nn.Linear(QUERY_DIM,2);self.event_proj=nn.Linear(EVENT_DIM,2)
        self.head=nn.Linear(2,9)
    def initialize(self,batch=1):
        z=torch.ones(batch,2);a=torch.ones(batch,2,3);s=torch.ones(batch,4)
        return z,a,s.clone(),s.clone(),s
    def step(self,x,state):
        z,a,alpha,beta,S=state
        z=self.cell.synapses(x,weights_plastic=S.reshape(len(x),2,2))
        # Deliberate independent synchronization regeneration every step.
        # Hooks must prevent regenerated S from entering actual injected P.
        S=S+torch.tensor([1.,2.,3.,4.])
        return self.head(z),(z,a,alpha+1,beta+1,S)
    def observe(self,s,event):
        _,s=self.step(self.event_proj(event),s);return s

class TestCMMContract(unittest.TestCase):
    def test_native_rewrites_b_and_readonly_freezes_each_block(self):
        core=FakeCMMCore().eval();stm=torch.ones(1,2,2);B=torch.ones(1,1,2)*3
        u=core.cell.memory_updater
        with cmm_guard(core.cell,"native") as a:
            _,new=u(stm,B)
        a.assert_calls(1)
        self.assertFalse(torch.equal(new,B))
        self.assertFalse(torch.equal(u.blocks[1].seen[-1][:,1:2],B))
        with cmm_guard(core.cell,"strict_readonly") as a:
            _,new=u(stm,B)
        a.assert_calls(1);self.assertEqual(a.blocks,2)
        self.assertTrue(torch.equal(new,B))
        self.assertTrue(torch.equal(u.blocks[0].seen[-1][:,1:2],B))
        self.assertTrue(torch.equal(u.blocks[1].seen[-1][:,1:2],B))
        self.assertGreater(a.discarded_nonzero_rewrites,0)
    def test_query_swap_clear_no_read_persist_isolation(self):
        core=FakeCMMCore().eval();s=core.initialize();donor=(*s[:2],s[2]+7,*s[3:])
        q=torch.randn(1,QUERY_DIM)
        for c,want in (("readonly",s[2]),("clear_B",torch.zeros_like(s[2])),("swap_B",donor[2]),("no_read",s[2])):
            with torch.inference_mode():
                outputs,after,a=cmm_query(core,s,q,3,c,donor)
            self.assertEqual(len(outputs),4);self.assertEqual(a.calls,4)
            self.assertTrue(torch.equal(after[2],want))
            if c=="no_read":
                self.assertEqual(a.blocks,0)
                self.assertEqual(core.cell.memory_updater.blocks[0].seen[-1].shape[1],3)
            else:
                self.assertEqual(a.blocks,8)
                self.assertTrue(torch.equal(core.cell.memory_updater.blocks[1].seen[-1][:,1:2],want))
            self.assertFalse(core.cell.memory_updater.exclude_ltm_tokens)
        self.assertTrue(torch.equal(s[2],core.initialize()[2]))
    def test_persist_discard_versus_block_readonly_history(self):
        core=FakeCMMCore().eval();s=core.initialize();events=torch.randn(5,1,EVENT_DIM)
        with torch.inference_mode():
            read,au=cmm_history(core,s,events,"strict_readonly")
            loose,av=cmm_history(core,s,events,"no_persistent_write")
        self.assertEqual(au.blocks,10);self.assertEqual(av.blocks,0)
        self.assertTrue(torch.equal(read[2],s[2]));self.assertTrue(torch.equal(loose[2],s[2]))

class TestPlasticContract(unittest.TestCase):
    def test_fixed_replacements_cover_regeneration_every_tick(self):
        core=FakePlasticCore().eval();s=core.initialize();donor=(*s[:-1],s[-1]*3)
        q=torch.randn(1,QUERY_DIM)
        for c in ("native","freeze_P","swap_P","clear_P","off_query_P"):
            core.cell.synapses.seen.clear()
            with torch.inference_mode():ys,after,a=plastic_query(core,s,q,3,c,donor)
            self.assertEqual(len(ys),4);self.assertEqual(a.calls,4);self.assertEqual(len(a.weight_injection),4)
            seen=core.cell.synapses.seen
            if c=="native":
                self.assertFalse(torch.equal(seen[0],seen[-1]))
            elif c=="freeze_P":self.assertTrue(all(torch.equal(p,s[-1].reshape(1,2,2)) for p in seen))
            elif c=="swap_P":self.assertTrue(all(torch.equal(p,donor[-1].reshape(1,2,2)) for p in seen))
            elif c=="clear_P":self.assertTrue(all(torch.count_nonzero(p)==0 for p in seen))
            else:self.assertTrue(all(p is None for p in seen))
            self.assertFalse(torch.equal(after[-1],s[-1]))  # sync regenerates independently
        self.assertTrue(torch.equal(s[-1],core.initialize()[-1]))
    def test_support_only_guard_and_restoration(self):
        core=FakePlasticCore().eval();s=core.initialize();ev=torch.randn(4,1,EVENT_DIM)
        with torch.inference_mode():
            _,a=plastic_history(core,s,ev,"off","support")
            self.assertEqual(a.calls,4)
            self.assertTrue(all(x is None for x in core.cell.synapses.seen))
            core.observe(s,ev[0])
            self.assertIsNotNone(core.cell.synapses.seen[-1])
    def test_actual_keyword_required_and_hook_removed_on_error(self):
        core=FakePlasticCore().eval()
        with self.assertRaises(RuntimeError):
            with plastic_guard(core.cell,"clear"):
                core.cell.synapses(torch.ones(1,2))  # no keyword; must fail closed
        # Hook removed even after failure.
        core.cell.synapses(torch.ones(1,2))

if __name__=="__main__":unittest.main(verbosity=2)
