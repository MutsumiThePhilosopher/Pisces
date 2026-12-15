"""Use controlled measurements for protocol tests. Measure the real backbone separately."""
from dataclasses import asdict
import unittest

from . import induction,observed_change as change,reconcile,test_exchange
from .__main__ import playback
from .basis import Record,Cut
from .conjecture import Problem
from .test_world_loop import example


class Language(unittest.TestCase):
    def setUp(self):
        self.spec = Problem("slice","op",("a","b"))
        self.states = change.domain(self.spec)
        self.rows = [change.Sample(str(i),self.states[i],i==3) for i in (0,1,3)]

    def run_test(self,**kw):
        return change.evaluate(self.spec,self.rows,self.states,[.1,.1,.9,.9],**kw)

    def test_forecasts_select_a_discriminating_probe(self):
        q = self.run_test()
        self.assertEqual(q["stories"],2)
        self.assertEqual(q["investigate"],2)
        self.assertEqual(q["explicit_probe"],2)
        self.assertEqual(q["disputed"],[2])
        self.assertGreater(q["success"][2],q["explicit"][2])
        for i,g in enumerate(q["gains"]):
            expected = induction.experiment([(x[i],*x) for x in q["forecasts"]],q["weights"],0.)
            self.assertAlmostEqual(expected["gains"][0],g)
        self.assertIsNone(self.run_test(price=.20)["investigate"])
        self.rows.append(change.Sample("last",self.states[2],False))
        q = self.run_test()
        self.assertEqual(q["status"],"supported_here")
        self.assertEqual(q["opposed"],[2])
        self.assertEqual(q["investigate"],None)
        self.assertEqual(q["success"],(0,0,0,1))

    def test_scope_failure_search_limit_and_missing_grammar_differ(self):
        self.assertEqual(self.run_test(limit=0)["status"],"unfinished")
        self.rows.append(change.Sample("duplicate",self.states[1],True))
        self.assertEqual(self.run_test()["status"],"incompatible")
        self.rows = [change.Sample(str(i),v,i in (1,2)) for i,v in enumerate(self.states)]
        self.assertEqual(self.run_test()["status"],"unrepresented")

    def test_equivalent_proposals_and_duplicate_questions_are_not_more_evidence(self):
        x = self.run_test()
        repeated = change.evaluate(self.spec,self.rows,[*self.states,self.states[2]],[.1,.1,.9,.9,.9])
        self.assertEqual(x["weights"],repeated["weights"])
        with self.assertRaises(ValueError):
            change.evaluate(self.spec,self.rows+self.rows,self.states,[.1,.1,.9,.9])

    def test_nontrivial_attribute_vocabulary_and_incomplete_budget(self):
        spec = Problem("室内","重新测量",("湿度","光照","位置","速度","空气","质量"))
        states = change.domain(spec)
        rows = [change.Sample(str(i),v,v[3]==change.SAME) for i,v in enumerate(states[:15])]
        result = change.evaluate(spec,rows,states[48:52],[.1]*4)
        self.assertEqual(result["patterns"],64)
        self.assertEqual(result["status"],"competing")
        self.assertLessEqual(result["examined"],256)
        self.assertEqual(result["examined"],result["total"])


class Shared(unittest.TestCase):
    # Same device, first attempted change in p refused. q and p are
    # reversed on the next screen. Target e only changes p (refused).
    setUpBase = test_exchange.Continuity.setUp
    call = test_exchange.Continuity.call
    study = test_exchange.Continuity.study

    def setUp(self):
        self.setUpBase()
        for k,row,ok in (("x",["x","y"],False),("y",["w","z"],True)):
            self.study("row","present",k,11,row,["self"])
            self.study("result","present","actual-"+k,11,k,ok,None)
        self.windows = [["past","r0"],["present","base"]]
        self.targets = ["d","e"]

    def start(self,uid="plan",mode="investigate",price=.01):
        ticket = self.call("predict",self.actions,.2)["ticket"]
        out = self.study("weigh",ticket,uid,13,"im",self.windows,self.targets,1,mode,price)
        return ticket,out

    def cut(self,origin):
        key = "forget-"+origin
        self.call("evidence",asdict(Record(key,key,15,("self",),"report",cuts=(Cut(origin),))))

    def next_context(self):
        self.study("scope","later",14,14,"change","use",["p","q"])
        for k,row in (("home",["0","1"]),("one",["0","2"]),("two",["3","1"])):
            self.study("row","later",k,14,row,["self"])
        self.study("result","later","entry",14,"home",True,None)
        self.windows = [*self.windows,["later","entry"]]
        self.targets = ["one","two"]

    def test_receipt_revises_action_reopens_on_withdrawal_and_replays(self):
        ticket,output = self.start()
        self.assertEqual(output["selected"],0)
        self.assertEqual(self.study("agenda",1)["issues"][0]["status"],"competing")
        self.assertEqual(self.study("pair",ticket,"present",self.targets)["subject"],"d")
        self.call("release",ticket,0)
        actual = self.study("receipt",ticket,self.actions[0],example(),.15,14,False)
        item = self.study("follow","plan")
        self.assertEqual(item["tests"][0]["receipt"],actual["observed"])
        self.assertEqual(len(item["tests"][0]["eliminated"]),1)
        self.assertEqual(item["after"]["success"],(0.,0.))
        self.assertEqual(item["past"]["stories"],2)
        self.next_context()
        _,after = self.start("next","choice")
        self.assertIsNone(after["selected"])
        self.assertEqual(after["report"]["unconstrained"],1)
        self.assertEqual(self.study("agenda",1)["unchecked"],1)
        self.assertIsNone(self.call("status")["ticket"])
        self.cut(actual["observed"])
        self.assertEqual(self.study("follow","next")["status"],"withdrawn")
        self.assertEqual(self.study("follow","plan")["status"],"competing")
        self.assertIsNotNone(self.call("occurrence","physical:"+ticket,"self",None))
        restored,proof = playback(self.mobile,"device",self.trace,reader=test_exchange.Stub())
        self.assertEqual(restored.status(),self.agent.status())
        self.assertEqual(proof["replayed_effects"],0)

    def test_unissued_choice_is_invalidated_by_new_facts_and_source_cuts(self):
        ticket,out = self.start()
        self.study("pair",ticket,"present",self.targets)
        self.study("result","present","new",13,"e",False,None)
        self.assertIsNone(self.call("status")["ticket"])
        self.cut("new")
        ticket,_ = self.start("newer")
        self.cut("r1")
        self.assertIsNone(self.call("status")["ticket"])
        self.assertEqual(self.study("follow","newer")["status"],"withdrawn")

    def test_model_cannot_release_unbound_or_expensive_choice(self):
        ticket,out = self.start(price=.4)
        self.assertIsNone(out["selected"])
        self.assertIsNone(self.call("status")["ticket"])
        ticket,out = self.start("fresh")
        with self.assertRaises(ValueError):
            self.call("release",ticket,out["selected"])
        with self.assertRaises(ValueError):
            self.study("pair",ticket,"present",self.targets[::-1])

    def test_recheck_scopes_without_counting_any_retransmission_twice(self):
        self.study("result","present","more",12,"x",False,"actual-x")
        self.assertEqual(len(reconcile.bind(self.agent.owner.history,self.windows,self.targets)[2]),3)
        with self.assertRaises(ValueError):
            reconcile.bind(self.agent.owner.history,self.windows[::-1],self.targets)
        with self.assertRaises(ValueError):
            reconcile.bind(self.agent.owner.history,self.windows*2,self.targets)
        self.study("result","present","echo",12,"d",True,"r1")
        with self.assertRaises(ValueError):
            reconcile.bind(self.agent.owner.history,self.windows,self.targets)
