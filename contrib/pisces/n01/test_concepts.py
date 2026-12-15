"""Theory construction, distinguishing tests and later disconfirmation."""
from dataclasses import asdict
import unittest

import torch

from . import concepts,induction,theory,world
from .__main__ import Session,playback
from .basis import Cut,Record
from .conjecture import Problem
from .test_world_loop import Trace,example


RAW = "一致|left == right\n状态|state == 'go'\n1"
NESTED = '[["一致",["eq","left","right"]],["状态",["is","state","go"]],1]'
ROWS = (("a","a","go"),("b","c","stay"),("d","d","stay"),("e","f","go"),("z","z","go"))


class Boolean(unittest.TestCase):
    def setUp(self):
        self.spec = Problem("one office","check",("left","right","state"))
        self.cases = list(zip(ROWS[:2],(True,False)))

    def test_two_notations_same_evaluation(self):
        p = concepts.examine(self.spec,self.cases,ROWS[2:],RAW,"infix")
        self.assertEqual(p,concepts.examine(self.spec,self.cases,ROWS[2:],NESTED))
        self.assertEqual(p["predictions"],[[True,False,True],[False,True,True]])
        self.assertEqual(p["differences"],[0,1])
        self.assertTrue(p["admissible"])
        text = "一|left == right and state == 'go'\n二|not (left != right) or state == 'go'\n2"
        self.assertTrue(concepts.examine(self.spec,self.cases,ROWS[2:],text,"infix")["admissible"])

    def test_no_guesses_or_external_operations(self):
        for part in ("unknown == 'go'","state == 'out'","left == read()","a.attr == right",
                     "left == right or unknown()","left == right == state","left == 3","left in right"):
            value = RAW.replace("left == right",part)
            report = concepts.critique(self.spec,self.cases,ROWS[2:],value,"infix")
            self.assertFalse(report["admissible"])
            self.assertIn("fault",report)

    def test_alignment_and_non_decisive(self):
        for text in (RAW.replace("'go'","'stay'"),RAW[:-1]+"3",RAW.replace("left == right","state == 'go'")):
            p = concepts.critique(self.spec,self.cases,ROWS[2:],text,"infix")
            self.assertFalse(p["admissible"])
            self.assertTrue(p["message"])

    def test_bounded_search_and_admissible_predictions(self):
        capped = induction.synthesize(self.spec,self.cases,ROWS[2:],limit=2)
        self.assertEqual(capped.examined,2)
        self.assertFalse(capped.completed)
        found = induction.synthesize(self.spec,self.cases,ROWS[2:])
        self.assertTrue(found.completed)
        self.assertEqual(len(set(found.forecasts)),found.groups)
        self.assertGreater(found.matches,found.groups)
        for h,p in zip(found.hypotheses,found.forecasts,strict=True):
            self.assertEqual(tuple(h.result(self.spec,r) for r in ROWS[:2]),(True,False))
            self.assertEqual(tuple(h.result(self.spec,r) for r in ROWS[2:]),p)
        self.assertIn((True,False,True),found.forecasts)
        self.assertIn((False,True,True),found.forecasts)

    def test_question_cost_is_compared_with_other_rows_only(self):
        cases = [(True,False,True),(False,True,True)]
        weights = induction.prior((.25,.25,.5),2)
        trial = induction.experiment(cases,weights,.249)
        self.assertEqual(trial["gains"],[.25,.25,0.])
        self.assertEqual(trial["choice"],0)
        self.assertIsNone(induction.experiment(cases,weights,.25)["choice"])
        self.assertIsNone(induction.experiment([(True,),(False,)],weights,0.)["choice"])
        for invalid in (True,-1.,float("nan")):
            with self.assertRaises(ValueError):
                induction.experiment(cases,weights,invalid)


class Research(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(94177)
        self.net = world.World(world.Spec(width=12,memory=8)).eval()
        self.active = Session(self.net,"v")
        self.log = Trace()
        self.call("begin",example())
        self.study("scope","x",1,1,"local observation","try",["left","right","state"])
        for i,r in enumerate(ROWS):
            self.study("row","x",str(i),2,list(r),["self"])
        self.study("result","x","first",3,"0",True,None)
        self.options = ["2","3"]
        self.actions = [[.25,.4,0,0,1,0,0],[.75,.4,0,0,1,0,0]]
        self.assertEqual(self.study("inquire",self.options,None)["status"],"insufficient_variation")
        self.study("result","x","second",4,"1",False,None)

    def call(self,*args):
        row = list(args)
        result = self.active(row)
        self.log.append("input",row)
        return self.log.append("output",result)

    def study(self,*args):
        return self.call("study",*args)

    def propose(self,uid="ideas",answer=RAW,earlier=None):
        packet = self.study("inquire",self.options,earlier)
        return self.study("suggest",uid,6,self.options,earlier,packet["ticket"],"frozen",answer)["check"]

    def test_conflicts_in_imagination_cannot_resolve_themselves(self):
        rejected = self.propose("false",RAW.replace("'go'","'stay'"))
        self.assertFalse(rejected["admissible"])
        self.assertTrue(self.propose(earlier="false")["admissible"])
        status = self.study("explain","ideas",["3","4"])
        self.assertIsNone(status["choice"])
        self.assertEqual(status["tests"],[])
        t = self.call("predict",self.actions,.12)["ticket"]
        choice = self.study("experiment",t,"ideas",self.options,True)
        self.assertEqual(choice["choice"],0)
        with self.assertRaises(ValueError):
            self.call("release",t,1)
        self.call("release",t,0)
        self.call("receipt",t,self.actions[0],example(),.1)
        self.study("result","x","t1",7,"2",True,None)
        stronger = self.study("explain","ideas",["3","4"])
        self.assertEqual(stronger["active"],[0])
        self.assertEqual(stronger["choice"],1)
        self.assertEqual(stronger["tests"],["t1"])
        ticket = self.call("predict",self.actions,.12)["ticket"]
        self.study("experiment",ticket,"ideas",["3","4"],False)
        update = self.study("result","x","t2",8,"3",True,None)
        self.assertIsNone(update["ticket"])
        self.assertEqual(self.study("explain","ideas",["4"])["active"],[])
        actor,proof = playback(self.net,"v",self.log)
        self.assertEqual(proof["replayed_effects"],0)
        self.assertEqual(self.active.status(),actor.status())

    def test_real_trial_retraction_reopens_question(self):
        self.propose()
        self.study("result","x","t1",7,"2",False,None)
        t = self.call("predict",self.actions,.12)["ticket"]
        choice = self.study("experiment",t,"ideas",["3","4"],False)
        self.assertEqual(choice["choice"],0)
        self.call("evidence",asdict(Record("cut","cut",8,("self",),"observation",cuts=(Cut("t1"),))))
        self.assertIsNone(self.call("status")["ticket"])
        self.assertEqual(self.study("explain","ideas",["4"])["active"],[0,1])

    def test_reordering_or_new_receipt_rejects_stale_proposal(self):
        packet = self.study("inquire",self.options,None)
        with self.assertRaises(ValueError):
            self.study("suggest","stale",5,self.options[::-1],None,packet["ticket"],"frozen",RAW)
        self.propose()
        t = self.call("predict",self.actions,.12)["ticket"]
        self.study("experiment",t,"ideas",self.options,True)
        state = self.study("result","x","more",7,"4",True,None)
        self.assertIsNone(state["ticket"])
        with self.assertRaises(ValueError):
            self.study("suggest","stale",8,self.options,None,packet["ticket"],"frozen",RAW)

    def test_paired_receipt_is_atomic_and_uses_the_chosen_row(self):
        self.propose()
        ticket = self.call("predict",self.actions,.12)["ticket"]
        self.study("experiment",ticket,"ideas",self.options,True)
        with self.assertRaises(ValueError):
            self.study("pair",ticket,"x",self.options[::-1])
        bound = self.study("pair",ticket,"x",self.options)
        self.assertEqual(bound["subject"],"2")
        self.call("release",ticket,0)
        before = self.active.status()
        image = example()
        for args in (("receipt",ticket,self.actions[0],image,.15),
                     ("study","receipt",ticket,self.actions[0],image,.15,7,"false"),
                     ("study","receipt",ticket,self.actions[1],image,.15,7,False),
                     ("study","receipt",ticket,self.actions[0],image,.15,-1,True)):
            with self.assertRaises(ValueError):
                self.call(*args)
            self.assertEqual(self.active.status(),before)
        restored,_ = playback(self.net,"v",self.log)
        self.active = restored
        out = self.study("receipt",ticket,self.actions[0],image,.15,7,False)
        self.assertTrue(out["eligible"])
        root = self.active.owner.history
        self.assertEqual(root.roots[out["observed"]],{"physical:"+ticket,"x","2"})
        self.assertEqual(self.study("explain","ideas",["3","4"])["active"],[1])
        with self.assertRaises(ValueError):
            self.study("receipt",ticket,self.actions[0],image,.15,7,False)
        self.study("result","x","again",8,"2",False,out["observed"])
        self.assertEqual(len(theory.measurements(self.active.owner.history,"x")),3)
        self.call("evidence",asdict(Record("retire","retire",9,("self",),"report",
                                          cuts=(Cut(out["observed"]),))))
        self.assertEqual(self.study("explain","ideas",["3","4"])["active"],[0,1])
        after,report = playback(self.net,"v",self.log)
        self.assertEqual((after.status(),report["replayed_effects"]),(self.active.status(),0))

    def test_no_answer_or_withdrawn_observation_is_not_a_counterexample(self):
        for i,ok in enumerate((None,False)):
            row = self.options[i]
            ticket = self.call("predict",self.actions[:1],.12)["ticket"]
            self.study("pair",ticket,"x",[row])
            self.call("release",ticket,0)
            if ok is not None:
                self.call("evidence",asdict(Record("retire","retire",7,("self",),"report",
                                                  cuts=(Cut(row),))))
            status = self.study("receipt",ticket,self.actions[0],example(),.1,8,ok)
            self.assertFalse(status["eligible"])
            self.assertEqual(status["received"],i+1)
            self.assertIsNotNone(self.active.owner.history.read(status["observed"]))
            self.assertEqual(len(theory.measurements(self.active.owner.history,"x")),2)

    def test_search_respects_retraction_and_unchanged_delivery(self):
        offered = self.options+["4"]
        packet = self.study("search","agenda",6,offered,.01,"uniform")
        self.assertEqual(packet["status"],"ranked")
        before = self.study("explain","agenda",offered)
        self.study("result","x","repost",7,"0",True,"first")
        self.assertEqual(before,self.study("explain","agenda",offered))
        self.study("result","x","probe",8,"2",True,None)
        current = self.study("explain","agenda",offered)
        self.assertEqual(current["tests"],["probe"])
        self.assertLess(len(current["active"]),len(before["active"]))
        self.assertEqual(current["success"][0],1.)
        self.call("evidence",asdict(Record("cut","cut",9,("self",),"report",cuts=(Cut("probe"),))))
        self.assertEqual(before,self.study("explain","agenda",offered))
        self.call("evidence",asdict(Record("base","base",10,("self",),"report",cuts=(Cut("first"),))))
        with self.assertRaises(ValueError):
            self.study("explain","agenda",offered)

    def test_insufficient_search_data_does_not_consult_a_backbone(self):
        self.call("evidence",asdict(Record("cut","cut",9,("self",),"report",cuts=(Cut("second"),))))
        def invalid(query):
            self.fail("no basis for a semantic comparison")
        self.active.reader = invalid
        self.assertEqual(self.study("search","agenda",11,self.options,.01,"semantic")["status"],
                         "insufficient_variation")
