"""Service isolation, disclosure-free action selection and calibrated branching."""
from dataclasses import replace
import importlib.util
import unittest

from .service import NOT_RUN,Receipt,Route,Status,generate,receive

enabled = all(importlib.util.find_spec(x) for x in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from .consult import Belief,Cost,Forecaster,Observed,expected,loss_terms,plan,revise
    from .consult_score import controls,evaluate
    from .encounters import pool
    from .recheck import Decoder,intervene
    from .semantic import Features
    from .slate import Resolver,Spec


class Simulation(unittest.TestCase):
    def test_an_outage_does_not_change_elapsed_time(self):
        for case in generate("fit",43773,64,disruption=1.):
            observed = case.window
            self.assertGreater(observed.uncovered,0)
            self.assertEqual(sum(t for _,t in observed.events)+observed.end_delay,
                             sum(t for _,t in case.scene.observed()))
            clean = receive(case.scene,case.ask,())
            self.assertEqual(clean.events,case.scene.observed())
            self.assertEqual(clean.uncovered,0)
            self.assertEqual(clean.end_delay,0)

    def test_timeouts_and_denials_do_not_return_text(self):
        found = set()
        for case in generate("dev",57239,512):
            for r in Route:
                event = case.execute(r)
                if event.status!=Status.RETURNED:
                    self.assertIsNone(event.text)
                found.add(event.status)
                if r==Route.KEEP or not case.meter.permitted[r-1]:
                    self.assertEqual(event,NOT_RUN)
                if event.status==Status.TIMEOUT:
                    self.assertEqual(event.elapsed,case.meter.timeout)
        self.assertEqual(found,set(Status))
        with self.assertRaises(ValueError):
            Receipt(Status.TIMEOUT,2.,"a date")


@unittest.skipUnless(enabled,"torch, numpy and safetensors required")
class Consult(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(967)
        snapshots,questions = pool("dev")
        data = Features(torch.randn(len(snapshots)+len(questions),4,16),snapshots+questions,"ref")
        net = Resolver(Spec(width=16,rank=16,hidden=16,sketch=8,depth=1)).eval().requires_grad_(False)
        net.memory.project.calibrate(data.rows[:len(snapshots)],data.rows[len(snapshots):])
        self.decoder = Decoder(net,data)
        self.cases = list(generate("dev",24031,32))
        self.seen = self.decoder.receive(self.cases)
        self.policy = Forecaster(self.seen.view.uncertainty.size(1))

    def test_current_view_cannot_reveal_future_return(self):
        changed = [replace(c,branches=(NOT_RUN,NOT_RUN)) for c in self.cases]
        altered = self.decoder.receive(changed)
        for x,y in zip(self.seen.view,altered.view):
            self.assertTrue(torch.equal(x,y))
        first = self.policy(self.seen.view)
        second = self.policy(altered.view)
        torch.testing.assert_close(first,second)
        expected_status = expected(first,self.seen.view).status
        self.assertTrue((expected_status[~self.seen.view.permitted][:,0]==1).all())
        targets = intervene(self.decoder,self.cases,self.seen)
        held = intervene(self.decoder,changed,altered)
        self.assertFalse(torch.equal(targets.status,held.status))
        loss_terms(first,self.seen.view,targets).sum().backward()
        for head in (self.policy.trust,self.policy.response,self.policy.service):
            self.assertGreater(float(head[-1].weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in self.decoder.model.parameters()))

    def test_information_denial_and_deterministic_response(self):
        allowed = torch.tensor([[True,True],[False,False]])
        p = torch.full((2,),.5)
        status = torch.zeros(2,2,4)
        status[:,:,3] = 1.
        duration = torch.zeros(2,2)
        rates = torch.tensor([[[.8,.8,.8],[1.,0.,1.]]]*2)
        beliefs = Belief(p,status,duration,torch.tensor([[.2,.5]]*2),rates)
        proposal = plan(beliefs,allowed)
        self.assertEqual(proposal.route.tolist(),[2,0])
        self.assertEqual(proposal.information[0,0],0.)
        self.assertAlmostEqual(float(proposal.information[0,1]),.693147,5)
        self.assertAlmostEqual(float(proposal.improvement[0,1]),.5)
        expensive = plan(beliefs,allowed,Cost((1.,1.),.0,.0))
        self.assertEqual(int(expensive.route.sum()),0)
        with self.assertRaises(ValueError):
            Cost(delay=-.1)

    def test_no_reply_no_revision(self):
        state = self.seen.context
        other = state.flip(0)
        flags = torch.ones(len(state),dtype=torch.bool)
        status = torch.arange(len(state))%4
        updated,changed = revise(state,other,status,flags,flags)
        self.assertTrue(torch.equal(changed,status==3))
        torch.testing.assert_close(updated[status!=3],state[status!=3])
        torch.testing.assert_close(updated[status==3],other[status==3])
        before,_ = revise(state,other,status,~flags,flags)
        torch.testing.assert_close(before,state)

    def test_shuffle_preserves_action_counts_and_permissions(self):
        view = self.seen.view
        opts = Cost((0.,0.),0.,1.)
        b = expected(self.policy(view),view)
        intent = plan(b,view.permitted,opts)
        conditions = controls(intent,b,view,opts,37471)
        rand = conditions["same_count_random"][0]
        torch.testing.assert_close(intent.route.sort().values,rand.sort().values)
        report = evaluate(self.decoder,self.policy,self.cases)
        self.assertEqual(report["policies"]["never"]["checks"],0)
        self.assertEqual(report["policies"]["planned"]["checks"],
                         report["policies"]["same_count_random"]["checks"])
        for v in report["policies"].values():
            self.assertEqual(v["correct"]["hits"],
                             report["policies"]["never"]["correct"]["hits"]+v["rescues"]-v["harm"])
            self.assertEqual(sum(v["actual_statuses"]),len(self.cases))
