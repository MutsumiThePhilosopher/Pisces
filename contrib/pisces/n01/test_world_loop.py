"""Check temporal order, receipt binding, and the distinction between prediction and evidence."""
import base64
from dataclasses import asdict
import io
import unittest

import torch

from . import world
from .__main__ import Session,playback,serve
from .joint_trace import encode
from .basis import Atom,Record,Cut,Support
from .world_loop import Condition


def example():
    return base64.b64encode(torch.randint(256,(100,160,3),dtype=torch.uint8).numpy().tobytes()).decode()


class Trace:
    def __init__(self):
        self.lines = []
        self.parent = "stub"

    def append(self,key,value):
        self.lines.append((key,value))
        return value

    def scan(self):
        return iter(self.lines)


class Owner(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(140)
        self.net = world.World(world.Spec(width=12,branches=3,memory=7)).eval()
        self.trace = Trace()
        self.owner = Session(self.net,"weights")
        self.first = example()
        self.next = example()
        self.motors = [[0,0,0,0,0,0,0],[.35,.56,0,1,0,0,0],[.35,.56,0,-1,0,0,0]]
        self.send("begin",self.first)

    def send(self,*args):
        request = self.trace.append("input",list(args))
        return self.trace.append("output",self.owner(request))

    def test_different_goals_never_write_facts(self):
        ticket = self.send("predict",self.motors,.08)["ticket"]
        initial = self.owner.status()
        a = self.send("goal",ticket,self.first,None)
        b = self.send("goal",ticket,self.next,None)
        self.assertEqual(len(a["scores"]),3)
        self.assertNotEqual(a["scores"],b["scores"])
        self.assertEqual(self.owner.status(),initial)
        self.send("cancel",ticket)
        with self.assertRaises(ValueError):
            self.owner(["release",ticket,0])
        new = self.send("predict",self.motors,.08)["ticket"]
        self.assertNotEqual(ticket,new)
        self.send("release",new,2)
        with self.assertRaises(ValueError):
            self.owner(["cancel",new])
        self.send("denied",new)
        self.assertEqual(initial["state"],self.owner.status()["state"])

    def test_rebuild_with_effect_in_flight(self):
        ticket = self.send("predict",self.motors,.08)["ticket"]
        self.send("release",ticket,1)
        loaded,proof = playback(self.net,"weights",self.trace)
        self.assertEqual(loaded.status(),self.owner.status())
        self.assertEqual(proof["replayed_effects"],0)
        self.owner = loaded
        with self.assertRaises(ValueError):
            self.owner(["release",ticket,1])
        with self.assertRaises(ValueError):
            self.owner(["receipt",ticket,self.motors[2],self.next,.11])
        self.send("receipt",ticket,self.motors[1],self.next,.11)
        self.assertEqual(self.owner.status()["received"],1)
        with self.assertRaises(ValueError):
            self.owner(["receipt",ticket,self.motors[1],self.next,.11])
        check,proof = playback(self.net,"weights",self.trace)
        self.assertEqual(check.status(),self.owner.status())
        self.trace.lines[1][1]["received"] = 1
        with self.assertRaises(ValueError):
            playback(self.net,"weights",self.trace)

    def test_input_stream(self):
        source = io.StringIO("".join(encode(v)+"\n" for v in
                       [["begin",self.first],["status"],["reconstruct"],["status"]]))
        results = []
        serve(self.net,"weights",Trace(),source,results.append)
        self.assertEqual(results[0],results[3])
        self.assertEqual(results[2]["pairs"],2)

    def test_revision_matches_clean_neural_and_fast_state(self):
        now = Atom("belongs",("input","workspace"))
        issue = Record("read","label",1,("self",),"report",reasons=(Support(now,1),))
        fix = Record("edit","review",5,("self",),"observation",cuts=(Cut("label"),))
        guarded = [asdict(Condition(now,2))]
        clean = Session(self.net,"weights")
        clean(["begin",self.first])
        self.send("evidence",asdict(issue))
        for act,frame,bindings in [(1,self.next,guarded),(2,self.first,[])]:
            for use in (self.send,lambda *xs:clean(list(xs))):
                ticket = use("predict",self.motors,.08,[],bindings)["ticket"]
                use("release",ticket,act)
                use("receipt",ticket,self.motors[act],frame,.12)
        self.assertNotEqual(self.owner.status()["state"],clean.status()["state"])
        ready = self.send("predict",self.motors,.08,guarded,[])["ticket"]
        touched = self.send("evidence",asdict(fix))
        self.assertEqual(touched["rebuilt"],1)
        self.assertEqual(touched["received"],2)
        self.assertEqual(touched["state"],clean.status()["state"])
        self.assertTrue(torch.equal(clean.owner.current.fast,self.owner.owner.current.fast))
        with self.assertRaises(ValueError):
            self.owner(["release",ready,2])
        self.assertEqual(self.send("ask",asdict(now),2,"self",2,64)["status"],"supported")
        self.assertEqual(self.send("ask",asdict(now),2,"self",None,64)["status"],"unknown")
        again = self.send("evidence",asdict(fix))
        self.assertEqual(again,touched)
        current,_ = playback(self.net,"weights",self.trace)
        self.assertEqual(current.status(),self.owner.status())

    def test_late_receipt_survives_invalidated_premise(self):
        event = Atom("linked",("input","view"))
        record = Record("read","report-a",2,("self",),"report",reasons=(Support(event,2),))
        dependencies = [asdict(Condition(event,2))]
        self.send("evidence",asdict(record))
        ticket = self.send("predict",self.motors,.08,dependencies,dependencies)["ticket"]
        self.send("release",ticket,1)
        self.send("evidence",asdict(Record("fix","report-b",4,("self",),"observation",
                                         cuts=(Cut("report-a"),))))
        active,_ = playback(self.net,"weights",self.trace)
        self.assertEqual(active.status(),self.owner.status())
        self.owner = active
        out = self.send("receipt",ticket,self.motors[1],self.next,.13)
        self.assertFalse(out["attributed"])
        self.assertEqual(out["received"],1)
        self.assertEqual(self.send("occurrence","physical:"+ticket,"self",None)["kind"],"receipt")
        self.assertEqual(self.send("occurrence","physical:"+ticket,"reader",None),None)
        self.assertEqual(float(active.owner.current.fast.abs().sum()),0)
        with self.assertRaises(ValueError):
            self.owner(["release",ticket,1])
        untrusted = self.send("predict",self.motors,.08,dependencies,[])["ticket"]
        with self.assertRaises(ValueError):
            self.owner(["release",untrusted,2])

    def test_replay_budget_can_force_abstention(self):
        s = Session(self.net,"weights",0)
        s(["begin",self.first])
        item = Atom("verified",("receipt",))
        s(["evidence",asdict(Record("notice","a",1,("self",),"report",reasons=(Support(item,1),)))])
        proposal = s(["predict",self.motors,.08,[],[asdict(Condition(item,1))]])
        s(["release",proposal["ticket"],1])
        s(["receipt",proposal["ticket"],self.motors[1],self.next,.08])
        revised = s(["evidence",asdict(Record("revocation","b",3,("self",),"report",cuts=(Cut("a"),)))])
        self.assertEqual(revised["replay_bytes"],0)
        self.assertTrue(revised["stale"])
        self.assertEqual(revised["received"],1)
        with self.assertRaises(ValueError):
            s(["predict",self.motors,.08])


if __name__=="__main__":
    unittest.main()
