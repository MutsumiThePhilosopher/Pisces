"""The same proposal, support view, alternate pasts, and real receipt."""
import unittest
from dataclasses import asdict,replace
import json

import torch

from . import world
from .__main__ import Session,playback
from .basis import Atom,Support,Record,Cut
from .interpretation import Scope
from .test_world_loop import Trace,example
from .world_loop import Condition


class Fixed:
    revision = "probe"

    def __init__(self,weights=(.6,.2,.2)):
        self.weights = weights

    def __call__(self,q):
        return self.weights


class Read(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13372)
        self.net = world.World(world.Spec(width=16,memory=8)).eval()
        self.source = Fixed()
        self.agent = Session(self.net,"world",reader=self.source)
        self.trace = Trace()
        self.q = "谁在值班？"
        self.a,self.b = [Atom("on-duty",(x,)) for x in ("west","east")]
        self.scope = Scope(("west","east"),(self.a,self.b),2,(.5,.5))
        self.note = Record("msg","message",2,("self",),"report","起初以为是 east，其实是 west。")
        self.registry = Record("list","list-proof",1,("self",),"receipt",self.scope.encode())
        self.moves = [[0,0,0,-1,0,0,0],[0,0,0,1,0,0,0]]
        self.first = example()
        self.second = example()
        self.send("begin",self.first)
        self.send("evidence",asdict(self.registry))
        self.send("evidence",asdict(self.note))

    def send(self,*args):
        row = self.trace.append("input",list(args))
        return self.trace.append("output",self.agent(row))

    def predict(self,uid="result"):
        return self.send("predict",self.moves,.1,[],[],uid)["ticket"]

    def learn(self,terms):
        ticket = self.send("predict",self.moves,.1,[],[asdict(Condition(atom,2)) for atom in terms])["ticket"]
        self.send("release",ticket,1)
        self.send("receipt",ticket,self.moves[1],self.second,.1)

    def read(self):
        return self.send("interpret","result",4,"msg","list",self.q)

    def test_interpretation_does_not_manufacture_evidence(self):
        self.learn([self.a])
        prev = self.agent.status()
        current = self.read()
        self.assertEqual(prev["state"],current["state"])
        self.assertEqual(current,self.read())
        history = self.agent.owner.history
        self.assertEqual(history.roots["result"],{"list-proof","message"})
        self.assertEqual(history.ask(self.a,2).status,"unknown")
        ticket = self.predict()
        split = self.agent.owner.pending.alternatives
        self.assertEqual(split.usage,((True,),(False,)))
        self.assertEqual(split.weights,(.7,.2+.1))
        p = self.agent.owner.pending.predictions[0]
        mean = sum(w*row[0].mean() for w,row in zip(split.weights,split.conditional))
        torch.testing.assert_close(p.mean(),mean)
        self.assertEqual(self.agent.status()["state"],prev["state"])
        self.send("investigate",ticket,self.first,.03,1.)
        self.send("release",ticket,1)
        self.send("evidence",asdict(Record("verified","independent",6,("self",),"receipt",
                                         reasons=(Support(self.b,2),))))
        self.send("receipt",ticket,self.moves[1],self.first,.11)
        self.assertEqual(self.agent.status()["received"],2)
        recovered,proof = playback(self.net,"world",self.trace,reader=self.source)
        self.assertEqual(recovered.status(),self.agent.status())
        self.assertEqual(proof["replayed_effects"],0)

    def test_same_decision_does_not_pay_for_confidence(self):
        self.source.weights = (0.,0.,1.)
        self.read()
        ticket = self.predict()
        prior = self.agent.status()
        advice = self.send("investigate",ticket,self.second,.1,1.)
        self.assertEqual(advice["weights"],(.5,.5))
        self.assertEqual(advice["gain"],0.)
        self.assertFalse(advice["inspect"])
        self.assertEqual(self.agent.status(),prior)
        self.send("evidence",asdict(Record("unrelated","else",7,("self",),"report","other")))
        self.assertEqual(self.agent.status()["ticket"],ticket)
        self.send("evidence",asdict(Record("withdraw","fix",8,("self",),"receipt",cuts=(Cut("message"),))))
        self.assertEqual(self.agent.status()["ticket"],None)
        with self.assertRaises(ValueError):
            self.agent(["predict",self.moves,.1,[],[],"result"])
        self.assertEqual(self.agent.owner.history.read("msg"),self.note)
        self.assertIsNotNone(self.agent.owner.history.available("result",2,known=prior["version"]))
        self.assertIsNone(self.agent.owner.history.available("result",2))

    def test_rebuild_is_conditional_even_when_live_state_stays_unchanged(self):
        gate = Atom("works",("call",))
        self.learn([self.a,gate])
        self.read()
        old = self.predict()
        self.assertEqual(self.agent.owner.pending.alternatives.usage,((False,),(False,)))
        before = self.agent.status()
        change = Record("working","heard",8,("self",),"receipt",reasons=(Support(gate,2),))
        self.send("evidence",asdict(change))
        self.assertEqual(self.agent.status()["state"],before["state"])
        self.assertIsNone(self.agent.status()["ticket"])
        ticket = self.predict()
        self.assertNotEqual(old,ticket)
        self.assertEqual(self.agent.owner.pending.alternatives.usage,((True,),(False,)))
        self.assertFalse(self.send("investigate",ticket,self.first,0.,0.)["inspect"])

    def test_interpretation_is_bound_to_reader_and_inputs(self):
        self.read()
        self.source.weights = (.2,.2,.6)
        with self.assertRaises(ValueError):
            self.agent(["predict",self.moves,.1,[],[],"result"])
        self.source.weights = (.6,.2,.2)
        self.send("evidence",asdict(Record("answer","receipt",6,("self",),"receipt",
                                         reasons=(Support(self.a,2),))))
        with self.assertRaises(ValueError):
            self.agent(["predict",self.moves,.1,[],[],"result"])
        self.assertEqual(self.agent.owner.history.ask(self.a,2).supporting,(("receipt",),))

    def test_unknown_inventory_does_not_become_an_exhaustive_partition(self):
        data = json.loads(self.registry.content)
        data["exclusive_complete"] = False
        register = replace(self.registry,uid="partial",origin="uncertain",content=json.dumps(data))
        self.send("evidence",asdict(register))
        with self.assertRaises(ValueError):
            self.agent(["interpret","result",4,"msg","partial",self.q])
        self.assertIsNone(self.agent.owner.history.read("result"))
        hidden = replace(self.note,uid="other",origin="new",audience=("neighbor",))
        self.send("evidence",asdict(hidden))
        with self.assertRaises(ValueError):
            self.agent(["interpret","result",4,"other","list",self.q])


if __name__=="__main__":
    unittest.main()
