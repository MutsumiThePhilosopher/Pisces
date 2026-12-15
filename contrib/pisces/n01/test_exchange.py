"""Two forms of evidence. These structural tests do not claim any pretrained accuracy."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors.torch import save_file
import torch

from . import backbone,exchange,exchange_compare,exchange_session,registration,world
from .__main__ import Session,playback
from .basis import Record,Cut
from .test_world_loop import Trace,example


class Interface(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4511)
        self.net = exchange.Link()

    def test_frozen_basis_keeps_later_training_signal_and_respects_cuts(self):
        shape = (4,5,exchange.WIDTH)
        prior = torch.zeros(shape)
        past = torch.randn(shape).requires_grad_()
        present = torch.randn(shape)
        outcomes = torch.tensor([True,False,True,False])
        state = self.net.remember(prior,past,outcomes)
        pred,z = self.net.anticipate(state,present)
        basis = torch.randn(exchange.BASIS,64)
        inserted = self.net.vectors(z,basis,.03)
        objective = inserted[:,:,8].sum()
        grads = torch.autograd.grad(objective,(past,self.net.write[0].weight,
                                                self.net.read[0].weight,self.net.to_language.weight))
        self.assertTrue(all(p.isfinite().all() and float(p.norm())>0 for p in grads))
        a = self.net.anticipate(state,present,read=False)
        b = self.net.anticipate(self.net.remember(prior,past,outcomes,write=False),present)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
        self.assertFalse(torch.equal(pred,b[0]))
        order = (2,4,1,0,3)
        shuffled = self.net.anticipate(state[:,order],present[:,order])
        torch.testing.assert_close(shuffled[0],pred)

    def test_paired_conditions_actually_disagree(self):
        for split in registration.TASKS:
            pool = list(registration.rows(split,38858,15,reorder=True))
            for left,right in zip(pool[::2],pool[1::2]):
                self.assertEqual(left.past,right.past)
                self.assertEqual(left.current,right.current)
                self.assertNotEqual(left.column,right.column)
                for view in (left.past,left.current):
                    a,b = [registration.measure(view,x.column) for x in (left,right)]
                    self.assertEqual(a,tuple(not x for x in b))
                self.assertEqual(sum(a),1)
            service = registration.Register(left.current,left.column)
            self.addCleanup(service.close)
            for _ in range(2):
                self.assertEqual((service.attempt(0),service.attempt(1)),a)
                self.assertEqual(service.db.execute("SELECT count(*) FROM entries").fetchone(),(1,))

    def test_versioned_restore_is_exact(self):
        with TemporaryDirectory() as root:
            file = Path(root)/"link.safetensors"
            save_file(self.net.state_dict(),str(file),metadata={"revision":"base",
                      "interface":backbone.file_id(exchange.__file__)})
            loaded = exchange_session.read_adapter(file,"base","cpu")
            self.assertTrue(all(not q.requires_grad and torch.equal(p,q)
                                for p,q in zip(self.net.parameters(),loaded.parameters())))
            with self.assertRaises(ValueError):
                exchange_session.read_adapter(file,"other","cpu")

    def test_scoring_uses_complete_matched_pairs(self):
        stats = exchange_compare.paired("11011011","10110100",repeats=100)
        self.assertEqual([stats[k] for k in ("wins","losses","ties")],[2,1,1])
        for a,b in [("11","1"),("1","1"),("",""),("11","?1")]:
            with self.assertRaises(ValueError):
                exchange_compare.paired(a,b)
        reference = exchange_compare.reference(registration.rows("dev",51455,10,reorder=True))
        self.assertEqual(reference["both"],10)
        view = registration.Window("trial",("left","right"),("a","b"),(("c","d"),))
        self.assertEqual(exchange_compare.exact(view,(False,),view)[1],"contradiction")
        self.assertEqual(exchange_compare.exact(view,(True,),view)[0],0)


class Stub:
    version = "fixture"

    def __init__(self):
        self.observed = []

    def write(self,view,outcomes,style):
        self.observed.append(("write",view,outcomes))
        sign = 1. if outcomes[-1] else -1.
        z = torch.full((1,len(view.fields),exchange.WIDTH),sign)
        return exchange.Impression(view.fields,z,self.version)

    def predict(self,impression,view,style,mode,older=""):
        self.observed.append(("predict",view,older))
        state = impression.select(view.fields,self.version)
        a = .75 if state.mean()>0 else .25
        return dict(success=[a,1.-a],language=None,forecast=None)


class Continuity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        self.mobile = world.World(world.Spec(width=12,memory=8)).eval()
        self.reader = Stub()
        self.trace = Trace()
        self.agent = Session(self.mobile,"device",reader=self.reader)
        self.actions = [[.25,.4,0,0,1,0,0],[.75,.4,0,0,1,0,0]]
        self.call("begin",example())
        self.study("scope","past",2,2,"prior","use",["p","q"])
        self.study("row","past","a",3,["first","origin"],["self"])
        self.study("row","past","b",3,["new","origin"],["self"])
        self.study("result","past","r0",4,"a",True,None)
        self.study("result","past","r1",5,"b",False,None)
        self.packed = self.study("retain","im",6,"past","r0",["r1"],0)
        self.study("scope","present",8,8,"now","use",["q","p"])
        for uid,values in (("c",["x","y"]),("d",["z","y"]),("e",["x","w"])):
            self.study("row","present",uid,9,values,["self"])
        self.study("result","present","base",10,"c",True,None)

    def call(self,*parts):
        row = list(parts)
        res = self.agent(row)
        self.trace.append("input",row)
        return self.trace.append("output",res)

    def study(self,*parts):
        return self.call("study",*parts)

    def forecast(self,mode="latent"):
        t = self.call("predict",self.actions,.2)["ticket"]
        result = self.study("anticipate",t,"im","present","base",["d","e"],1,mode)
        return t,result

    def test_sealed_old_state_changes_a_real_selection_and_replays(self):
        self.assertEqual(self.packed["bytes"],96)
        t,out = self.forecast()
        self.assertEqual(out["choice"],1)
        self.assertFalse(out["old_text"])
        self.assertFalse(self.reader.observed[-1][2])
        self.assertNotIn("origin",str(self.reader.observed[-1]))
        self.assertNotIn("'origin'",repr(self.agent.workspace.live["im"]))
        self.assertEqual(set(vars(self.agent.workspace.live["im"].latent)),{"keys","state","revision"})
        with self.assertRaises(ValueError):
            self.call("release",t,1)
        self.study("pair",t,"present",["d","e"])
        with self.assertRaises(ValueError):
            self.call("release",t,0)
        self.call("release",t,1)
        new,proof = playback(self.mobile,"device",self.trace,reader=Stub())
        self.assertEqual(proof["replayed_effects"],0)
        self.assertEqual(new.status(),self.agent.status())
        self.agent = new
        result = self.study("receipt",t,self.actions[1],example(),.15,11,True)
        self.assertEqual(result["subject"],"e")
        self.assertTrue(result["eligible"])

    def test_withdrawal_or_new_evidence_invalidates_a_pending_selection(self):
        t,info = self.forecast("structured")
        self.assertTrue(info["old_text"])
        self.assertIn("origin",self.reader.observed[-1][2])
        self.study("pair",t,"present",["d","e"])
        self.study("result","present","new",11,"d",False,None)
        self.assertIsNone(self.call("status")["ticket"])
        t = self.call("predict",self.actions,.2)["ticket"]
        with self.assertRaises(ValueError):
            self.study("anticipate",t,"im","present","base",["d","e"],1,"latent")
        self.call("cancel",t)
        self.call("evidence",asdict(Record("clear","clear",11,("self",),"report",cuts=(Cut("new"),))))
        t,_ = self.forecast()
        self.call("evidence",asdict(Record("expired","expired",12,("self",),"report",cuts=(Cut("r1"),))))
        self.assertIsNone(self.call("status")["ticket"])
        with self.assertRaises(ValueError):
            self.forecast()

    def test_new_result_requires_fresh_write_even_after_cancellation(self):
        t,_ = self.forecast()
        self.study("result","past","again",10,"b",False,"r1")
        self.assertEqual(self.call("status")["ticket"],t)
        self.study("row","past","f",11,["changed","origin"],["self"])
        self.study("result","past","later",12,"f",True,None)
        self.assertIsNone(self.call("status")["ticket"])
        with self.assertRaises(ValueError):
            self.study("retain","edited",13,"past","r0",["r1"],0)
        with self.assertRaises(ValueError):
            self.forecast()
        self.assertEqual(self.study("retain","edited",13,"past","r0",["r1","later"],0)["sources"],2)

    def test_impression_cannot_be_reinterpreted_or_reconfirmed(self):
        self.study("result","past","again",10,"b",False,"r1")
        with self.assertRaises(ValueError):
            self.study("retain","second",11,"past","r0",["r1","again"],0)
        self.reader.version = "unrelated"
        with self.assertRaises(ValueError):
            self.forecast()

    def test_changed_tensor_or_missing_result_does_not_drive_a_decision(self):
        mem = self.agent.workspace.live["im"]
        with torch.inference_mode():
            mem.latent.state.zero_()
        with self.assertRaises(ValueError):
            self.forecast()
