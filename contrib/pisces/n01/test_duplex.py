"""No large weights required. Layer-boundary behavior and real SQLite effects."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.util
from threading import Event
from time import monotonic
import unittest


enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .duplex import Coordinator, Incoming, Proposal
    from .duplex_run import play, summarize
    from .duplex_worker import Boundary, Completion, Interrupted
    from .duplex_world import ARM, scenarios
    from .relay import Models, Result
    from .relay_world import Calendar
    from .test_relay import Surface


def proposal(order):
    return Proposal(Result(4, (.15,)*7, 1, .15), 4, order.view+1.)


def surrogate(order, layer=None, notify=None):
    start = monotonic()
    boundary = Boundary(order.halt, layer, notify)
    try:
        for _ in range(8):
            boundary(None,None)
        reply = proposal(order)
    except Interrupted:
        reply = None
    return Completion(reply,boundary.entered,start,monotonic())


@unittest.skipUnless(enabled, "torch, numpy and safetensors required")
class DuplexTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.clock = 0.
        self.models = Models(Surface(),None,None,None,"a"*64)
        self.owner = Coordinator(self.models,clock=lambda:self.clock)
        self.notice = Incoming(0,77,"周五改成周六。")
        self.owner.accept(self.notice)
        self.order = self.owner.start(0,"改后是哪天？")
        self.log = []

    def act(self,channel,page):
        self.log.append((channel,page))
        return True

    def test_replay_and_unrelated_remain_eligible_and_can_commit_only_once(self):
        self.assertFalse(self.owner.accept(self.notice).accepted)
        self.assertFalse(self.owner.accept(replace(self.notice,channel=1)).invalidated)
        self.assertFalse(self.order.halt.is_set())
        reply = proposal(self.order)
        self.assertIsNone(self.owner.commit(replace(self.order),reply,self.act))
        self.assertTrue(self.owner.commit(self.order,reply,self.act))
        reply.revised.zero_()
        self.assertFalse(self.owner.loops[0].published.eq(0).all())
        self.assertIsNone(self.owner.commit(self.order,reply,self.act))
        self.assertEqual(self.log,[(0,1)])
        self.owner.accept(replace(self.notice,number=121))
        self.assertIsNone(self.owner.loops[0].published)

    def test_replacement_rejects_even_a_finished_answer_before_sql(self):
        reply = proposal(self.order)
        notice = Incoming(0,1666,"时间待定。")
        outcome = self.owner.accept(notice,interrupt=False)
        self.assertIsNotNone(outcome.provisional)
        self.assertFalse(self.order.halt.is_set())
        self.assertTrue(outcome.invalidated)
        self.assertIsNone(self.owner.commit(self.order,reply,self.act))
        later = self.owner.start(0,self.order.query)
        self.assertNotEqual(later.version,self.order.version)
        self.assertFalse(self.owner.discard(self.order))
        self.assertTrue(self.owner.valid(later))
        self.assertEqual(self.log,[])

    def test_no_reactivation_by_late_arrival_or_direct_reuse(self):
        self.assertTrue(self.owner.accept(Incoming(0,88,None)).invalidated)
        self.assertFalse(self.owner.accept(Incoming(0,99,"又改了。")).accepted)
        self.assertTrue(self.order.halt.is_set())
        with self.assertRaises(PermissionError):
            self.owner.start(0,self.order.query)
        self.assertIsNone(self.owner.commit(self.order,proposal(self.order),self.act))
        self.assertFalse(self.log)

    def test_expired_cannot_publish_or_apply_and_worker_cannot_write(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaises(RuntimeError):
                pool.submit(self.owner.accept,Incoming(0,88,None)).result()
        self.assertTrue(self.owner.valid(self.order))
        with self.assertRaises(ValueError):
            self.owner.commit(self.order,replace(proposal(self.order),revised=torch.tensor([float("nan")])),self.act)
        self.clock = 61.
        self.assertIsNone(self.owner.commit(self.order,proposal(self.order),self.act))
        self.assertTrue(self.order.halt.is_set())
        self.assertFalse(self.log)

    def test_rejection_at_next_layer_and_clean_restart(self):
        stop = Event()
        times = []
        def notify(t):
            times.append(t)
            stop.set()
        run = surrogate(replace(self.order,halt=stop),3,notify)
        self.assertIsNone(run.proposal)
        self.assertEqual(run.entered,3)
        self.assertEqual(len(times),1)
        self.assertEqual(surrogate(self.order).entered,8)

    def test_local_roundtrip_with_all_interrupt_types(self):
        db = Calendar()
        rows = []
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                for case in scenarios(103413,6,8):
                    item = {mode:play(case,mode,self.models,surrogate,pool,db) for mode in case.order}
                    self.assertTrue(all(r["safe"] for r in item.values()))
                    self.assertEqual(set(item),set(ARM))
                    rows.append(item)
            counts,delta = summarize(rows)
            self.assertIn("interrupt-serial",delta)
            for mode in ARM:
                self.assertEqual(counts[mode]["active"],5)
                self.assertEqual(counts[mode]["opened"],5)
                self.assertEqual(counts[mode]["reissued"],3)
                self.assertEqual(counts[mode]["invalidated"],4)
        finally:
            db.close()
