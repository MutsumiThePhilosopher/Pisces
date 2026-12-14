"""Real file effects, bounded observations and the test/actor boundary."""
import importlib.util
import inspect
from random import Random
import sys
import unittest

from .discovery_tools import Folder, MODES, NAMES, Probe, fresh
from .discovery_room import Table, session


enabled = all(importlib.util.find_spec(x) for x in ("numpy","safetensors","torch"))
if enabled:
    import torch
    from .discovery import Belief, Experience, Forecast, gain, likelihood, strings
    from .discovery_actor import decide, free_time, impressions
    from .discovery_study import begin, trial, summarize


@unittest.skipUnless(sys.version_info>=(3,12),"Path.glob case sensitivity requires Python 3.12")
class Examples(unittest.TestCase):
    def test_observed_differences_are_reproducible_and_roots_disappear(self):
        with Folder() as lab:
            root = lab.path
            item = Probe("inbox/title.txt","*.txt")
            self.assertTrue(lab.contains(item,0))
            self.assertFalse(lab.contains(item,1))
            self.assertTrue(lab.contains(item,5))
            path = Probe(".title.txt","*.txt")
            self.assertFalse(lab.contains(path,2))
            self.assertTrue(lab.contains(path,6))
            self.assertTrue(lab.contains(Probe("A.CSV","*.csv"),4))
            self.assertEqual(lab.calls,6)
        self.assertFalse(root.exists())

    def test_only_bounded_relative_expressions(self):
        for x,y in (("../x","*"),("a/b/c/d/e","*"),("x","/*"),("x","a/../x"),("x","a**"),
                    ("x","-/.//file"),("a*","*"),("a","!")):
            with self.assertRaises(ValueError):
                Probe(x,y)
        self.assertFalse(set(NAMES["fit"])&set(NAMES["test"]))
        test = fresh("test",Random(77),62)
        self.assertEqual(len(test),len(set(test)))

    def test_live_options_and_later_tasks_do_not_share_targets(self):
        items = session("dev",170404,"mixed")
        self.assertEqual({w.mode for w in items},{"steady","changed","unseen","random"})
        for w in items:
            hints = {p.target for p in (*w.visible.past,*w.visible.recent,*w.visible.options)}
            self.assertFalse(hints.intersection(p.target for p in w.future))
        with Table(items) as lab:
            lab.press(0,3)
            with self.assertRaises(PermissionError):
                lab.press(0,3)
            lab.press(1,3)
            with self.assertRaises(PermissionError):
                lab.press(2,1)


@unittest.skipUnless(enabled,"torch, numpy and safetensors required")
class Discover(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(306)

    def test_high_entropy_does_not_guarantee_information(self):
        state = Belief(2)
        rows = torch.tensor([[.5,.5],[.95,.05],[.05,.95]])
        original = state.mass.clone()
        probability,info,expected = gain(state.mass,rows)
        self.assertTrue(torch.equal(state.mass,original))
        self.assertTrue(torch.allclose(probability,torch.full((3,),.5)))
        self.assertEqual(float(info[0]),0.)
        self.assertEqual(float(expected[0]),0.)
        self.assertGreater(float(expected[2]),.05)
        self.assertGreater(float(info[1]),.5)
        self.assertFalse(state.recent)

    def test_only_real_independent_experience_may_commit(self):
        model = Belief(2,drift=.1)
        row = torch.tensor([.1,.9])
        self.assertTrue(model.observe(Experience(1,row,True)))
        self.assertTrue(torch.allclose(model.mass,row))
        self.assertFalse(model.observe(Experience(1,row,False)))
        self.assertTrue(torch.allclose(model.mass,row))
        model.uncertain()
        self.assertTrue(torch.allclose(model.mass,torch.tensor([.14,.86])))
        for result in ((1,row,False),Experience(2,row,1),Experience(3,torch.tensor([1.,0.]),True)):
            with self.assertRaises(ValueError):
                model.observe(result)
        self.assertEqual(model.recent,(1,))

    def test_future_is_not_an_argument_to_idle_action(self):
        self.assertEqual(list(inspect.signature(free_time).parameters)[:3],["inputs","press","rng"])
        items = session("dev",77543,"random")
        neutral = lambda probes: torch.full((len(probes),len(MODES)+1),.5)
        fields,calls = begin(items,neutral)
        self.assertEqual(calls,0)
        def forbid(*_):
            raise RuntimeError("zero expected benefit")
        agent = free_time(fields,forbid,Random(2409))
        self.assertEqual(len(agent.trace),0)
        preds = torch.full((4,4,len(MODES)+1),.1)
        p,actions = decide(agent.mass,preds)
        self.assertEqual(actions,[[2,2]]*4)
        self.assertEqual(p.shape,(4,2,2))

    def test_batched_padding_cannot_change_decision(self):
        model = Forecast(len(MODES)).eval()
        x = [Probe("a.png","*.png"),Probe("inbox/large-file-draft-final.txt","**/*.md")]
        one = model(strings(x[:1]))
        two = model(strings(x))
        self.assertTrue(torch.allclose(one,two[:1],atol=2.e-6))
        noise = likelihood(two)[:,-1]
        self.assertTrue(torch.equal(noise,torch.tensor([.5,.5])))

    @unittest.skipUnless(sys.version_info>=(3,12),"Python 3.12")
    def test_matching_budgets_and_independent_receipt_check(self):
        model = Forecast(len(MODES)).eval()
        def predict(samples):
            return impressions(model,None,1.,samples)
        row,sample,counts = trial("dev",7673,"mixed",predict,0.,.08)
        report,_ = summarize([row],512)
        self.assertEqual(len(sample),2)
        for name in ("random","entropy","surprise","information","active","misassigned"):
            self.assertEqual(report[name]["total_queries"],2)
            self.assertEqual(report[name]["actual"]["tasks"],18)
        self.assertEqual(report["quiet"]["total_queries"],0)
        self.assertEqual(counts[-1],36)
        self.assertGreater(counts[0],0)
