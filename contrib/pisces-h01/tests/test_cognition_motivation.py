"""Offline proposal/negatives for motivation; no network or model calls."""
from dataclasses import replace
import unittest

from pisces_h01.continuity.cognition_motivation import (
    Deferred, Hypothesis, MotivationState, Probe, Resources, Wander,
    defer, information_gain, propose, settle,
)


class Motivation(unittest.TestCase):
    def setUp(self):
        self.h = (Hypothesis("A", 1, ("src-a",)), Hypothesis("B", 1, ("src-b",)))
        self.r = Resources("paired", 100, 12, 4, frozenset(("src-a", "src-b", "probe-result")))
        self.state = MotivationState()
        self.useful = Probe("inspect", "paired", "inquiry", (("A", 0.9), ("B", 0.1)), 2, ("probe-result",))
        self.flat = replace(self.useful, id="echo", likelihoods=(("A", 0.8), ("B", 0.8)))

    def test_binary_information_gain_and_counterfactual(self):
        self.assertGreater(information_gain(self.h, self.useful), .5)
        self.assertAlmostEqual(information_gain(self.h, self.flat), 0.0)
        certain = (replace(self.h[0], weight=999), self.h[1])
        self.assertLess(information_gain(certain, self.useful), 0.02)
        malformed = replace(self.useful, likelihoods=(("A", 0.9), ("A", 0.1)))
        self.assertEqual(information_gain(self.h, malformed), 0)
        got = propose(self.r, self.state, self.h, (self.flat, self.useful))
        self.assertEqual((got.kind, got.id), ("probe", "inspect"))
        self.assertEqual(got.refs, ("probe-result", "src-a", "src-b"))
        self.assertEqual(propose(self.r, self.state, certain, (self.useful,)).kind, "noop")

    def test_proposal_cannot_escape_scope_targets_or_reserve(self):
        for resource, probe in (
            (self.r, replace(self.useful, scope="elsewhere")),
            (self.r, replace(self.useful, refs=("foreign",))),
            (self.r, replace(self.useful, cost=8.01)),
            (replace(self.r, interrupted=True), self.useful),
            (replace(self.r, idle=False), self.useful),
            (replace(self.r, available=4), self.useful),
        ):
            with self.subTest(resource=resource, probe=probe):
                result = propose(resource,self.state,self.h,(probe,))
                self.assertEqual((result.kind, result.refs), ("noop", ()))

    def test_feedback_learns_cooldown_and_can_favor_other_probe(self):
        fixed = replace(self.useful, id="steady", cost=2.5)
        first = propose(self.r, self.state, self.h, (fixed, self.useful))
        self.assertEqual(first.id, "inspect")
        held = settle(self.state, first, self.r.now, "unchanged", base_cooldown=10)
        self.assertEqual(held.history[0].until, 120)
        self.assertEqual(propose(self.r, held, self.h, (self.useful,)).kind, "noop")
        no_longer_cooldown = replace(self.r, now=125)
        self.assertEqual(propose(no_longer_cooldown, held, self.h, (self.useful, fixed)).id, "steady")
        learned = settle(self.state, first, self.r.now, "useful", base_cooldown=10)
        self.assertEqual(learned.history[0].until, 110)
        self.assertEqual(propose(no_longer_cooldown, learned, self.h, (self.useful, fixed)).id, "inspect")
        self.assertFalse(self.state.history)

    def test_wander_or_quiet_and_interruption_recovers_existing_thread(self):
        candidate = Wander("revisit", "paired", "old-thread", 1, ("src-a", "src-b"))
        ungrounded = replace(candidate, refs=("src-a", "src-a"))
        self.assertEqual(propose(self.r, self.state, wanders=(ungrounded,)).kind,"noop")
        result = propose(self.r, self.state, wanders=(candidate,))
        self.assertEqual((result.kind, result.thread), ("wander", "old-thread"))
        state = settle(self.state, result, 100, "interrupted")
        self.assertFalse(state.history)
        self.assertEqual(state.deferred[0].thread, "old-thread")
        self.assertEqual(propose(replace(self.r, interrupted=True), state).kind, "noop")
        self.assertEqual(propose(replace(self.r, authorized_refs=frozenset(("src-a",))), state).kind, "noop")
        resumed = propose(self.r, state)
        self.assertEqual((resumed.kind, resumed.thread, resumed.refs), ("resume", "old-thread", result.refs))
        self.assertTrue(settle(state, resumed, 110, "unchanged").deferred)
        self.assertFalse(settle(state, resumed, 110, "resumed").deferred)
        off_scope = defer(self.state, Deferred("else", "outside", ("src-a",)))
        self.assertEqual(propose(self.r, off_scope).kind, "noop")
