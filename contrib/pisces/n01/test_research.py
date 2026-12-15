"""Scope, competing interpretations and falsification on the sensory Session."""
from dataclasses import asdict
import json
import unittest

import torch

from . import theory,world
from .__main__ import Session,playback
from .basis import Cut,Record,Support
from .conjecture import Problem,parse,prompt
from .test_world_loop import Trace,example
from .world_loop import Condition


class Kernel(unittest.TestCase):
    def setUp(self):
        self.spec = Problem("test period","request",("a","b","c"))
        self.cases = tuple(theory.Trial(str(y),str(y),x,ok,str(y)) for y,(x,ok) in enumerate((
            (("n","p","r"),True),(("m","p","r"),True),(("n","q","r"),False))))

    def test_coverage_is_not_proof(self):
        summary = [theory.check(self.spec,k,self.cases) for k in self.spec.fields]
        self.assertEqual([r.state for r in summary],["counterexample","consistent_here","counterexample"])
        self.assertEqual(summary[0].contradictions,(("0","2"),))
        self.assertEqual(summary[1].unseen,1)
        self.assertEqual(summary[2].tested,3)
        self.assertEqual(theory.check(self.spec,"a",self.cases,0).state,"unfinished")
        self.assertEqual(theory.check(self.spec,"a",self.cases[:2]).state,"untested")
        result = theory.forecast(self.spec,"b",self.cases,("n","?","r"))
        self.assertIsNone(result["ok"])

    def test_repetition_and_untrusted_output(self):
        self.assertEqual(theory.check(self.spec,"a",self.cases*4).tested,3)
        for invalid in ("garbage","{}",'["x","b","text"]','["a","b","c","more"]','["b","","x"]'):
            self.assertIsNone(parse(self.spec,invalid))
        data = [(r.values,r.ok) for r in self.cases]
        with self.assertRaises(ValueError):
            prompt(self.spec,data,feedback=[("b",0,1)])
        with self.assertRaises(ValueError):
            prompt(self.spec,data,feedback=[("b",1,2)])
        self.assertIn("反例",prompt(self.spec,data,feedback=[("a",0,2)]))


class InOneLoop(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(525811)
        self.model = world.World(world.Spec(width=12,branches=3,memory=7)).eval()
        self.session = Session(self.model,"version-a")
        self.trace = Trace()
        self.motor = [[.43,.21,0,0,1,0,0],[.82,.56,0,0,1,0,0]]
        self.first = example()
        self.call("begin",self.first)
        self.add("scope","scope",0,5,"fixed window","test",["a","b","c"])
        self.call("evidence",asdict(Record("note","claim",1,("self","other"),"report","trust c")))
        self.add("prior","scope","initial",2,"c","note")
        for i,fields in enumerate((["x","p","r"],["y","p","r"],["x","q","r"])):
            self.add("row","scope","m"+str(i),3,fields,["self"])
        self.add("result","scope","r0",4,"m0",True,None)
        self.add("result","scope","r1",5,"m1",True,None)

    def call(self,*items):
        request = list(items)
        out = self.session(request)
        self.trace.append("input",request)
        return self.trace.append("output",out)

    def add(self,*parts):
        return self.call("study",*parts)

    def submit(self,uid,col,options=None):
        if options is None:
            options = {"note":"note"}
        packet = self.add("prepare","scope",options)
        self.add("submit","scope",uid,7,options,packet["ticket"],"frozen",json.dumps([col,"why","limit"]))

    def disagree(self):
        return self.add("result","scope","r2",6,"m2",False,None)

    def test_revise_without_promoting_guesses(self):
        targets = ["m2","m1"]
        self.assertEqual(self.add("choose","scope","initial",targets)["choice"],0)
        self.disagree()
        self.assertIsNone(self.add("choose","scope","initial",targets)["choice"])
        self.submit("guess","a")
        result = self.add("choose","scope","guess",targets)
        self.assertEqual(result["status"],"opposed")
        self.assertIsNone(result["choice"])
        options = {"note":"note","retry":["guess"]}
        self.assertIn("反例",self.add("prepare","scope",options)["text"])
        self.submit("new","b",options)
        self.add("test","local",8,"new")
        self.call("evidence",asdict(Record("edit","edit",9,("self",),"receipt",cuts=(Cut("claim"),))))
        with self.assertRaises(ValueError):
            self.add("choose","scope","new",targets)
        self.assertEqual(self.add("choose","scope","local",targets)["choice"],1)
        self.assertIsNone(self.call("occurrence","edit","other",None))
        self.assertEqual(self.call("occurrence","note","self",None)["content"],"trust c")
        self.call("evidence",asdict(Record("cut","cut",11,("self",),"receipt",cuts=(Cut("r0"),))))
        with self.assertRaises(ValueError):
            self.add("choose","scope","local",targets)

    def test_no_credit_or_stale_model_results(self):
        pkt = self.add("prepare","scope",{})
        historical = self.call("status")["version"]
        self.disagree()
        with self.assertRaises(ValueError):
            self.add("submit","scope","late",7,{},pkt["ticket"],"known",'["a","b","c"]')
        self.assertEqual(self.add("review","scope",512,historical)[2]["state"],"consistent_here")
        self.assertEqual(self.add("review","scope",512,None)[2]["state"],"counterexample")
        self.submit("f","a")
        self.assertEqual(self.session.owner.history.roots["f"],{"scope","m0","m1","m2","r0","r1","r2","claim"})
        with self.assertRaises(ValueError):
            self.add("test","invalid",8,"f")
        with self.assertRaises(ValueError):
            self.call("evidence",asdict(Record("bad","bad",9,("self",),"report",
                       reasons=(Support(theory.key("scope","a"),5),))))

    def test_one_feedback_recomputes_motion_and_cancels_only_the_unreleased_action(self):
        attr = [asdict(Condition(theory.key("scope","c"),5))]
        first = self.call("predict",self.motor,.15,[],attr)["ticket"]
        self.call("release",first,0)
        self.call("receipt",first,self.motor[0],example(),.1)
        ticket = self.call("predict",self.motor,.15)["ticket"]
        self.add("protect",ticket,"scope","initial",["m2","m1"])
        with self.assertRaises(ValueError):
            self.call("release",ticket,1)
        before = self.call("status")
        revised = self.disagree()
        self.assertEqual(revised["rebuilt"],1)
        self.assertIsNone(revised["ticket"])
        self.assertNotEqual(before["state"],revised["state"])
        self.assertIsNotNone(self.call("occurrence","physical:"+first,"self",None))
        self.submit("better","b")
        plan = self.call("predict",self.motor,.15)
        solution = self.add("protect",plan["ticket"],"scope","better",["m2","m1"])
        self.call("release",plan["ticket"],solution["choice"])
        self.call("evidence",asdict(Record("withdraw","w",8,("self",),"receipt",cuts=(Cut("claim"),))))
        restored,proof = playback(self.model,"version-a",self.trace)
        self.assertEqual(proof["replayed_effects"],0)
        self.assertEqual(restored.status()["release"],1)
        with self.assertRaises(ValueError):
            restored(["release",plan["ticket"],1])
        after = restored(["receipt",plan["ticket"],self.motor[1],example(),.15])
        self.assertEqual(after["received"],2)

    def test_invalid_repost_does_not_partially_commit(self):
        self.add("result","scope","duplicate",7,"m0",True,"r0")
        self.assertEqual(self.add("review","scope",512,None)[1]["total"],1)
        initial = self.call("status")
        with self.assertRaises(ValueError):
            self.add("result","scope","invalid",8,"m0",False,"r0")
        self.assertEqual(initial,self.call("status"))

    def test_global_explicit_control_and_ambiguity(self):
        before = self.call("status")
        self.assertEqual(self.add("enumerate","scope","finite",5,3)["status"],"ambiguous")
        self.assertEqual(self.call("status"),before)
        self.disagree()
        partial = self.add("enumerate","scope","finite",7,8)
        self.assertEqual(partial,dict(status="unfinished",comparisons=8))
        self.assertIsNone(self.call("occurrence","finite","self",None))
        out = self.add("enumerate","scope","finite",7,9)
        self.assertEqual(out,dict(status="one_supported",comparisons=9,field="b"))
        self.assertEqual(self.add("choose","scope","finite",["m2","m1"])["choice"],1)

    def test_cross_study_defeat_reaches_an_unissued_action(self):
        self.submit("law","c",{})
        self.add("scope","t",7,5,"different window","another action",["p","q"])
        opts = {"bridge":"law"}
        packet = self.add("prepare","t",opts)
        self.add("submit","t","mapped",9,opts,packet["ticket"],"frozen",'["p","why","limit"]')
        for i in range(2):
            self.add("row","t","f"+str(i),10,["one",str(i)],["self"])
            self.add("result","t","out"+str(i),10,"f"+str(i),True,None)
        ticket = self.call("predict",self.motor,.12)["ticket"]
        self.add("protect",ticket,"t","mapped",["f0","f1"])
        self.assertIsNone(self.disagree()["ticket"])
        with self.assertRaises(ValueError):
            self.add("choose","t","mapped",["f0","f1"])
