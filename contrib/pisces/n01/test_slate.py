import importlib.util
import unittest

enabled = all(importlib.util.find_spec(n) for n in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from torch.nn import functional as F
    from .encounters import pool
    from .event_data import evaluation,pack,training
    from .event_fit import losses,projected
    from .event_score import Outcome,score
    from .semantic import Features
    from .slate import Resolver,Spec


@unittest.skipUnless(enabled,"torch + safetensors + numpy required")
class Slots(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(117)
        self.c = Spec(width=32,rank=16,hidden=16,sketch=8,depth=1,channels=(1,2))
        self.model = Resolver(self.c).eval()
        self.mem = self.model.memory
        x,y = pool("dev")
        self.data = Features(torch.randn(len(x)+len(y),4,32),x+y,"test")
        self.mem.project.calibrate(self.data.rows[:len(x)],self.data.rows[len(x):])
        self.design = list(evaluation("dev",51673,9))
        self.batch = pack(self.design,self.data.index,self.c.slots)
        self.state,self.q = self.batch.inputs(*projected(self.model,self.data),self.mem)

    def test_forward_simulation_equals_replay(self):
        for state,(history,_) in zip(self.state,self.design):
            running = self.mem.empty(1)
            for line,dt in history.observed():
                running = self.mem.observe(running,self.data.vectors([line]),torch.tensor([dt]))
            torch.testing.assert_close(state,running[0])
            self.assertEqual(state.numel()*state.element_size(),self.c.bytes)
            aged = self.mem.age(running,torch.tensor([0.]))
            torch.testing.assert_close(aged,running)
        with self.assertRaises(ValueError):
            self.mem.age(self.state,-torch.ones(len(self.state)))

    def test_new_observation_is_affected_only_by_current_and_previous(self):
        state = self.mem.empty(1)
        x = self.data.rows[:1].clone().requires_grad_(True)
        state = self.mem.observe(state,x,torch.tensor([1.]))
        self.assertTrue(torch.equal(state[:,:-1],self.mem.empty(1)[:,:-1]))
        state[:,-1,3].sum().backward()
        self.assertGreater(float(x.grad.norm()),0.)
        for _ in range(self.c.slots):
            state = self.mem.observe(state,self.data.rows[1:2],torch.tensor([2.]))
        self.assertEqual(state[0,0,-2],14)
        self.assertTrue(torch.equal(state[0,0,:-2],state[0,-1,:-2]))

    def test_no_labels_or_cross_question_inference(self):
        original = self.state.clone()
        raw = self.model(self.state,self.q)
        rev = self.model(self.state.flip(0),self.q.flip((0,1)))
        for x,y in zip(raw,rev):
            torch.testing.assert_close(x.flip((0,1)),y)
        for j in range(6):
            singleton = self.model(self.state,self.q[:,j:j+1])
            torch.testing.assert_close(singleton.word[:,0],raw.word[:,j],atol=1.e-5,rtol=1.e-5)
        self.assertTrue(torch.equal(original,self.state))
        empty = self.model(self.state*0,self.q)
        self.assertTrue(torch.equal(empty.context,torch.zeros_like(empty.context)))
        self.assertTrue(torch.equal(empty.word[0,0].expand_as(empty.word),empty.word))

    def test_disable_temporal_order_loses_order(self):
        raw = self.model(self.state,self.q,time=False)
        other = self.model(self.state.flip(1),self.q,time=False)
        torch.testing.assert_close(raw.context,other.context,atol=1.e-5,rtol=1.e-5)
        torch.testing.assert_close(raw.scores,other.scores.flip(-1),atol=1.e-5,rtol=1.e-5)

    def test_relative_time_translation_and_gradients(self):
        from .relative import Relative,relative_signals
        weights = torch.tensor([[[[0.,.5,0.,.5]]]])
        ages = torch.tensor([[80.,40.,30.,0.]])
        result = relative_signals(weights,ages)
        torch.testing.assert_close(result[0,0,:,0],torch.tensor([-1.,-.5,0.,.5]))
        torch.testing.assert_close(result,relative_signals(weights,ages+3600))
        other = relative_signals(weights,ages,use_order=False,use_gaps=False)
        self.assertEqual(float(other.abs().sum()),0.)
        net = Relative(self.c).eval()
        net.memory.load_state_dict(self.mem.state_dict())
        before = net(self.state,self.q)
        after = net(self.mem.age(self.state,torch.ones(len(self.state))*1800),self.q)
        torch.testing.assert_close(before.word,after.word)
        blank = net(self.state,self.q,time=False)
        reverse = net(self.state.flip(1),self.q,time=False)
        torch.testing.assert_close(blank.word,reverse.word,rtol=1.e-5,atol=1.e-5)
        losses(before,self.batch).sum().backward()
        for x in (net.affinity,net.order):
            self.assertGreater(float(x.weight.grad.norm()),0.)

    def test_three_objectives_and_pointer_trainable(self):
        raw = self.model(self.state,self.q)
        losses(raw,self.batch).sum().backward()
        for tensor in (self.model.word.weight,self.model.policy[0].weight,self.model.predict[0].weight,
                       self.model.questions[2].weight,self.model.pointer[1].weight):
            self.assertGreater(float(tensor.grad.norm()),0.)

    def test_scoring_perfect_controls_and_missing_views(self):
        gold = self.batch
        answer = F.one_hot(gold.target,8).float()
        perfect = Outcome(answer,gold.pages.float(),gold.target,gold.source)
        stats = score(self.design,perfect)
        self.assertEqual(stats["paired_all_twelve"],dict(success=9,total=9))
        self.assertEqual(stats["intervened_both"]["joint"]["success"],9)
        self.assertEqual(stats["forecast_brier"],0.)
        self.assertEqual(stats["changed_unrelated"]["success"],0)
        self.assertEqual(sum(stats["source_confusions"].values()),0)
        wrong = Outcome(answer,gold.pages.float(),gold.target.unflatten(0,(-1,2)).flip(1).flatten(0,1),gold.source)
        stats = score(self.design,wrong)
        self.assertEqual(stats["intervened_both"]["joint"]["success"],0)
        self.assertEqual(stats["unrelated_both"]["joint"]["success"],45)
        with self.assertRaises(ValueError):
            score(self.design,Outcome(answer,gold.pages.float()+2,gold.target,gold.source))

    def test_training_temporal_contrast_covers_unknown(self):
        training_rows = list(training(2167,60))
        self.assertTrue(any(scene.evidence(q)[1].day==7 for scene,questions in training_rows for q in questions))
        self.assertGreater(len({tuple(q.role for q in qs) for _,qs in training_rows}),1)

    def test_lessons_only_change_training_language(self):
        from .lessons import materials,sampled
        qs = set(materials())
        self.assertEqual(len(qs),288)
        for key in ("fit","dev","test"):
            self.assertFalse(qs&set(pool(key)[1]))
        for (a,x),(b,y) in zip(training(15,50),sampled(15,50),strict=True):
            self.assertEqual(a,b)
            self.assertEqual([a.evidence(q) for q in x],[b.evidence(q) for q in y])
            self.assertTrue(all(r.text==s.text or s.text in qs for r,s in zip(x,y)))
