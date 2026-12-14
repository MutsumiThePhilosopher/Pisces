import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .continuity import Life,Mark,RETAIN,interpret
    from .slate import Memory,Spec


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Lifecycle(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(52347)
        self.mem = Memory(Spec(width=16,rank=12,sketch=4,hidden=16,depth=1))
        self.contract = "c"*64
        self.agent = Life(self.mem,self.contract)
        self.vector = torch.randn(self.mem.c.row-2)
        self.agent.observe(Mark(25,"report",True),self.vector,13.)
        self.agent.observe(Mark(27,"observation",True),-self.vector,2.)

    def check(self,agent):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"state.safetensors"
            key = agent.save(path)
            with self.assertRaises(FileExistsError):
                agent.save(path)
            with self.assertRaises(ValueError):
                Life.load(path,self.mem,"d"*64,key)
            with self.assertRaises(ValueError):
                Life.load(path,self.mem,self.contract,"a"*64)
            restored = Life.load(path,self.mem,self.contract,key)
            self.assertEqual(restored.digest(),agent.digest())
            return restored

    def test_waiting_decision_keeps_original_state_across_checkpoint(self):
        life = self.agent
        origin = life.state.clone()
        now = life.seconds
        request = life.propose(6,15.)
        self.assertNotIn("at_issue",life.tensors())
        life = self.check(life)
        life.advance(2.25)
        self.assertIn("at_issue",life.tensors())
        life = self.check(life)
        self.assertTrue(life.allowed(request))
        receipt = Mark(264,"receipt",False)
        self.assertEqual(life.settle(request,"received",.18,receipt,self.vector),"received")
        self.assertEqual(life.seconds,now+2.25+.18)
        self.assertEqual(life.recall().seconds,now)
        self.assertTrue(torch.equal(life.recall().state,origin))
        self.assertEqual(life.settle(request,"received",.1,receipt,self.vector),"obsolete")
        self.assertEqual(len(life.archive),1)
        self.check(life)

    def test_provenance_replay_and_hypotheses_cannot_become_live_evidence(self):
        life = self.agent
        snapshot = life.digest()
        self.assertFalse(life.observe(Mark(25,"report",True),self.vector,10))
        branch = interpret(self.mem,life.state,self.vector)
        with self.assertRaises(ValueError):
            life.observe(branch,self.vector,1.)
        with self.assertRaises(ValueError):
            life.observe(Mark(41,"receipt",True),self.vector,1.)
        self.assertEqual(life.digest(),snapshot)
        t = life.propose(6,10.)
        self.assertEqual(life.settle(t,"received",.5,Mark(27,"receipt",False),-self.vector),"repeat")
        self.assertEqual(len(life.marks),2)
        self.assertFalse(life.archive)
        origin = life.seconds
        life.think(32)
        self.assertEqual(life.seconds,origin)
        self.assertEqual(life.internal,32)

    def test_interruption_and_withdrawal_invalidate_a_decision(self):
        life = self.agent
        old = life.propose(6,10.)
        life.revoke([25])
        self.assertFalse(life.allowed(old))
        self.assertEqual(life.settle(old,"received",.1,Mark(29,"receipt",False),self.vector),"obsolete")
        with self.assertRaises(ValueError):
            life.propose(6,2.)
        next_op = life.propose(7,10.)
        life.observe(Mark(61,"report",True),self.vector,.5)
        self.assertFalse(life.allowed(next_op))
        self.assertIsNone(life.at_issue)
        life = self.check(life)
        late = life.propose(7,2.)
        self.assertEqual(life.settle(late,"timeout",3.),"expired")
        self.assertFalse(life.archive)

    def test_replay_is_an_independent_copy_and_history_is_bounded(self):
        life = self.agent
        for i in range(5):
            life.settle(life.propose(7,3.),"timeout",1.)
        self.assertEqual(len(life.archive),RETAIN)
        before = life.recall().state
        life.recall().state.zero_()
        self.assertTrue(torch.equal(before,life.recall().state))
        self.check(life)

    def test_rejected_vector_does_not_partly_age_or_change_memory(self):
        before = self.agent.digest()
        with self.assertRaises(ValueError):
            self.agent.observe(Mark(31,"report",True),self.vector*torch.nan,100.)
        self.assertEqual(self.agent.digest(),before)
