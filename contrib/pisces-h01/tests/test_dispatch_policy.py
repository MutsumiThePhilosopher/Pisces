"""C08/C16, M11. Bounds frozen in migration/M0.md, not fit to measured waits."""
import random
import unittest
from pisces_h01.codec import Rejected
from pisces_h01.continuity.scheduler import Arbiter, Ready, Scheduling
from pisces_h01.continuity.ledger import Cumulative, usage


class SchedulingTests(unittest.TestCase):
    def test_C08_saturated_bounded_opportunities_and_restart(self):
        for seed in (719, 720, 721, 722, 723):
            g = random.Random(seed)
            a = Arbiter()
            ordinary = [Ready("t"+str(i), weight=1+i%4) for i in range(8)]
            ix = {r.thread: -1 for r in ordinary}
            for i in range(1600):
                g.shuffle(ordinary)
                queue = ordinary+[Ready("excess"), Ready("urgent", True)]
                d = a.decide(queue)
                chosen = d["winner"]
                self.assertEqual(d["waiting"], ["excess"])
                a.commit(d)
                self.assertLessEqual(a.burst, 4)
                a.settle(chosen, g.randint(1, 300000))
                if chosen in ix:
                    ix[chosen] = i
                self.assertLessEqual(max(i-k for k in ix.values()), a.cfg.bound)
                if i % 67 == 66:
                    a = Arbiter(restored=a.snapshot())
            self.assertTrue(all(k > 0 for k in ix.values()))
            self.assertEqual(a.cfg.bound, 120)

    def test_C16_affinity_ablation_and_wait_credit(self):
        def run(affinity):
            a = Arbiter(Scheduling(retain_focus=affinity))
            result = []
            for i in range(8):
                d = a.decide([Ready("a"), Ready("b")])
                a.commit(d)
                a.settle(d["winner"], 5)
                result.append(d["winner"])
            d = a.decide([Ready("b")])
            a.commit(d)
            self.assertEqual(a.decide([Ready("a"), Ready("b")])["gap"]["a"], 0)
            return result
        self.assertEqual(run(True), list("aabbaabb"))
        self.assertEqual(run(False), list("abababab"))

    def test_deferred_ordinary_work_only_loses_an_equal_service_tie(self):
        arbiter = Arbiter(Scheduling(ready_gap=1, retain_focus=False))
        offered = [Ready("a", deferred=True), Ready("b")]
        first = arbiter.decide(offered)
        self.assertEqual((first["winner"], first["reason"]), ("b", "service"))
        arbiter.commit(first)
        second = arbiter.decide(offered)
        self.assertEqual((second["winner"], second["reason"]), ("a", "fairness_due"))

        ordinary = Arbiter(Scheduling(retain_focus=False))
        ordinary.commit(ordinary.decide(offered))
        ordinary.settle("b", 5)
        self.assertEqual(ordinary.decide(offered)["winner"], "a")

        urgent = Arbiter().decide([Ready("a", priority=True, deferred=True), Ready("b", priority=True)])
        self.assertEqual((urgent["winner"], urgent["reason"]), ("a", "interaction"))

    def test_M11_incremental_cumulative_and_missing_tail(self):
        acc = Cumulative(fresh=True)
        c = dict(in_tok=40, out_tok=30, think_tok=21)
        for _ in range(2):
            acc.note("one", c)
        self.assertEqual(acc.finish("one"), c)
        self.assertEqual(acc.finish("one"), c)
        with self.assertRaisesRegex(Rejected, "late_total"):
            acc.note("one", c)
        acc.note("two", dict(in_tok=90, out_tok=55, think_tok=41),
                 last=dict(in_tok=20, out_tok=5))
        self.assertEqual(acc.finish("two"), dict(in_tok=50, out_tok=25, think_tok=20))
        self.assertIsNone(acc.finish("missing"))
        acc.note("unknown_prior", dict(in_tok=175, out_tok=61))
        self.assertIsNone(acc.finish("unknown_prior"))
        with self.assertRaises(Rejected):
            acc.note("lower", c)
        with self.assertRaises(Rejected):
            usage({"think_tok": 14, "out_tok": 9})
        with self.assertRaises(Rejected):
            usage({"in_tok": 4, "cached": 3, "uncached": 2})
