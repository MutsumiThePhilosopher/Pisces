"""Small deterministic stand-ins exercise per-room evidence and cold recovery."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("numpy","torch","safetensors"))
if enabled:
    import torch
    from .centered import Neutral
    from .consult import Forecaster
    from .crossday import Desk
    from .crossday_world import Course
    from .initiative import Inquiry
    from .relay import Models
    from .service import Status
    from .test_relay import Surface


@unittest.skipUnless(enabled,"requires PyTorch, numpy and safetensors")
class RoomIntegrity(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(30191)
        self.sense = Surface()
        inquiry = Inquiry(16,4)
        modules = [inquiry,Forecaster(20),Neutral(16)]
        self.models = Models(self.sense,*(n.eval().requires_grad_(False) for n in modules),"7"*64)
        # Encourage test proposals; the production experiment loads checkpoint weights.
        inquiry.fuse[-1].bias[4] = 20.
        self.desk = Desk(self.models,2)
        run = self.desk.process
        run("advance",0,0.)
        for i in range(2):
            run("open",i)
            run("observe",i,813,"first "+str(i),True)
        self.request = run("propose",[(0,0.),(1,0.)],23,75.)["request"]

    def test_one_request_across_channels_and_no_reuse(self):
        i,n,k = self.request
        run = self.desk.process
        with self.assertRaises(ValueError):
            run("propose",[(1-i,0.)],99,75.)
        with self.assertRaises(ValueError):
            run("check",1-i,n,k)
        run("advance",1,30.5)
        self.assertTrue(run("check",*self.request))
        self.assertEqual(run("finish",*self.request,int(Status.RETURNED),881,"second"),"received")
        with self.assertRaises(ValueError):
            run("finish",*self.request)
        self.assertEqual(len(self.desk.loops[1-i].life.marks),1)
        self.assertEqual(len(self.desk.loops[i].life.marks),2)
        with self.assertRaises(ValueError):
            run("propose",[(i,0.)],0,75.)

    def test_resume_does_not_grant_a_fresh_lifetime(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/"checkpoint"
            pin = self.desk.save(root)
            revived = Desk.resume(self.models,root,pin)
            self.assertEqual(revived._describe(),self.desk._describe())
            revived.process("advance",1,76.)
            self.assertFalse(revived.process("check",*self.request))
            before = len(self.sense.calls)
            with self.assertRaises(ValueError):
                revived.process("finish",*self.request,int(Status.RETURNED),881,"discard")
            self.assertEqual(revived.process("finish",*self.request),"obsolete")
            self.assertEqual(len(self.sense.calls),before)
            with self.assertRaises(ValueError):
                Desk.resume(self.models,root,"0"*64)

    def test_interruption_does_not_contaminate_other_activity(self):
        i = self.request[0]
        run = self.desk.process
        run("advance",1,30.)
        prior = self.desk.loops[1-i].life.digest()
        run("revoke",i)
        self.assertFalse(run("check",*self.request))
        self.assertEqual(run("finish",*self.request),"obsolete")
        self.assertEqual(self.desk.loops[1-i].life.digest(),prior)
        with self.assertRaises(ValueError):
            run("advance",2,19.)
        with self.assertRaises(ValueError):
            run("observe",i,900,"not permitted",False)

    def test_continuous_and_resumed_trajectories_agree(self):
        ledger = []
        for restarts in ((),(4,19)):
            course = Course(78111,60,[12,20])
            actor = Desk(self.models,2)
            try:
                for t in range(course.ticks+1):
                    course.step(t,t*30.+.02*(t%5),actor.process)
                    if t in restarts:
                        with TemporaryDirectory() as temp:
                            root = Path(temp)/"snapshot"
                            actor = Desk.resume(self.models,root,actor.save(root))
                ledger.append((course.summary(),actor._describe()))
            finally:
                course.close()
        self.assertEqual(ledger[0],ledger[1])
        self.assertEqual(ledger[0][0]["all"]["n"],8)
