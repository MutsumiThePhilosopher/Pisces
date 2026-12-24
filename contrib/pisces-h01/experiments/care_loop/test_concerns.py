import dataclasses
import json
import unittest

from pisces_h01.continuity.cognition_attention import DEBT_CAP
from .concerns import nominations, reduce, select_concerns
from .contracts import ConcernEvent, Opportunity


def opportunity(id="a", subject="subject", scope="private", goal="goal-a",
                refs=("r1",), at=1, value=.8, urgency=.5, helpability=.7,
                confidence=.9):
    return Opportunity(id, subject, scope, goal, refs, value, urgency,
                       helpability, confidence, at)


def observe(ref="e0", at=1, **kwargs):
    o = opportunity(at=at, **kwargs)
    return ConcernEvent(ref, at, o.scope, "observe", o)


def control(kind, at, target="a", *, outcome=None, ref=None, scope="private"):
    return ConcernEvent(ref or f"{kind}-{at}", at, scope, kind,
                        target=target, outcome=outcome)


def view(events, now=100000, allowed=("r1", "r2", "r3", "r4", "r5"), scope="private"):
    return reduce(events, scope, now, allowed)


def candidate_ids(board):
    return tuple(card["id"] for group in board["broadcasts"] for card in group["cards"])


def other_card(ident, ref, kind="reflect", priority=.001):
    return dict(id=ident, kind=kind, refs=(ref,), scope=("private",),
                priority=priority, question=None, body="unrelated activity")


class ConcernReplay(unittest.TestCase):
    def test_observation_opens_with_expected_priority(self):
        c, = view([observe()])
        self.assertEqual(c.state, "open")
        self.assertEqual(c.refs, ("r1",))
        self.assertAlmostEqual(c.priority, .9 * (.30*.8+.20*.5+.20*.7)/.70)
        self.assertEqual(c.attempts, 0)
        self.assertEqual(c.last_review, None)

    def test_no_goal_no_opportunity(self):
        self.assertEqual(view([]), ())
        with self.assertRaises(ValueError):
            view([observe(goal="")])

    def test_cannot_act_on_infeasible_or_zero_evidence(self):
        for kw in (dict(helpability=0), dict(confidence=0), dict(refs=())):
            if kw.get("refs") == ():
                with self.assertRaises(ValueError):
                    view([observe(**kw)])
                continue
            c, = view([observe(**kw)])
            self.assertEqual(c.state, "dormant")
            self.assertEqual(nominations((c,), allowed_refs={"r1"}), ())

    def test_elapsed_does_not_increase_priority_or_reopen(self):
        events = [observe(), control("dormant", 2)]
        self.assertEqual(view(events, 2), view(events, 1000000))
        self.assertEqual(view(events)[0].state, "dormant")

    def test_same_evidence_with_changed_scores_no_escalation(self):
        events = [observe(), observe("e1", 2, value=1, urgency=1, helpability=1)]
        self.assertEqual(view(events, 1), view(events, 2))

    def test_new_evidence_can_reopen_dormant(self):
        events = [observe(), control("dormant", 2), observe("e1", 3, refs=("r2",))]
        c, = view(events)
        self.assertEqual((c.state, c.refs), ("open", ("r2",)))
        self.assertEqual(c.last_review, 2)

    def test_helpfulness_revision_lowers_state(self):
        events = [observe(), observe("e1", 2, refs=("r2",), helpability=0)]
        self.assertEqual(view(events)[0].state, "dormant")

    def test_resolution_reactivation_requires_new_evidence(self):
        events = [observe(), control("resolve", 2), observe("e1", 3)]
        self.assertEqual(view(events)[0].state, "resolved")
        events.append(observe("e2", 4, refs=("r2",)))
        self.assertEqual(view(events)[0].state, "open")

    def test_no_ref_toggle_reopening(self):
        events = [observe(), observe("e1", 2, refs=("r2",)),
                  control("dormant", 3), observe("e2", 4)]
        self.assertEqual(view(events)[0].state, "dormant")

    def test_stale_arriving_observation_does_not_reopen(self):
        stale = ConcernEvent("e2", 3, "private", "observe",
                             opportunity(at=1, refs=("r2",)))
        events = [observe(), control("resolve", 2), stale]
        self.assertEqual(view(events)[0].state, "resolved")

    def test_explicit_owner_reject_wins_over_new_material_and_alias(self):
        events = [observe(), control("reject", 2),
                  observe("e2", 3, id="alias", refs=("r2",)),
                  control("activate", 4, target="alias")]
        c, = view(events)
        self.assertEqual((c.id, c.state), ("a", "closed"))
        self.assertEqual(nominations((c,), allowed_refs={"r1", "r2"}), ())

    def test_authorization_requires_post_authorization_evidence(self):
        events = [observe(), control("reject", 2),
                  observe("e2", 3, refs=("r2",)), control("authorize", 4),
                  observe("e3", 5, refs=("r2",))]
        self.assertEqual(view(events)[0].state, "dormant")
        events.append(observe("e4", 6, refs=("r3",)))
        self.assertEqual(view(events)[0].state, "open")

    def test_permission_withdrawal_does_not_restore_old_refs(self):
        events = [observe(), control("withdraw", 2)]
        self.assertEqual(view(events, allowed=()), ())
        events.append(observe("e2", 3, refs=("r2",)))
        self.assertEqual(view(events, allowed=("r2",)), ())
        events.extend((control("authorize", 4), observe("e3", 5, refs=("r3",))))
        self.assertEqual(view(events, allowed=("r3",))[0].state, "open")

    def test_revoked_evidence_suppresses_active_view_and_board(self):
        events = [observe(), control("activate", 2)]
        self.assertEqual(view(events)[0].state, "active")
        self.assertEqual(view(events, allowed=()), ())
        self.assertEqual(nominations(view(events, 1), allowed_refs=()), ())

    def test_interruption_without_attempt_preserves_open_state(self):
        events = [observe(), control("activate", 2), control("interrupt", 3)]
        c, = view(events)
        self.assertEqual(c.state, "open")
        self.assertEqual(c.attempts, 0)

    def test_pending_action_interruption_waits_for_verification(self):
        events = [observe(), control("activate", 2), control("attempt", 3),
                  control("interrupt", 4), observe("e2", 5, refs=("r2",))]
        c, = view(events)
        self.assertEqual((c.state, c.attempts), ("dormant", 1))
        self.assertEqual(c.refs, ("r2",))
        self.assertFalse(nominations((c,), allowed_refs={"r2"}))
        events.append(control("feedback", 6, outcome="resolved"))
        self.assertEqual(view(events)[0].state, "resolved")

    def test_ineffective_feedback_reduces_priority_after_reactivation(self):
        events = [observe(), control("activate", 2), control("attempt", 3),
                  control("feedback", 4, outcome="unhelpful"),
                  observe("e2", 5, refs=("r2",))]
        first = view(events, 1)[0].priority
        updated = view(events)[0]
        self.assertEqual((updated.state, updated.attempts), ("open", 1))
        self.assertAlmostEqual(updated.priority, first/2)

    def test_success_removes_some_penalty_but_does_not_guarantee_resolution(self):
        events = [observe(), control("activate", 2), control("attempt", 3),
                  control("feedback", 4, outcome="failed"), observe("e2", 5, refs=("r2",)),
                  control("activate", 6), control("attempt", 7),
                  control("feedback", 8, outcome="helpful")]
        self.assertEqual(view(events)[0].state, "dormant")
        events.append(observe("e3", 9, refs=("r3",)))
        self.assertAlmostEqual(view(events)[0].priority, view(events, 1)[0].priority)

    def test_declined_feedback_equals_explicit_block(self):
        events = [observe(), control("activate", 2), control("attempt", 3),
                  control("feedback", 4, outcome="declined"), observe("e2", 5, refs=("r2",))]
        self.assertEqual(view(events)[0].state, "closed")

    def test_unknown_feedback_not_promoted_to_resolution(self):
        events = [observe(), control("activate", 2), control("attempt", 3),
                  control("feedback", 4, outcome="unknown")]
        self.assertEqual(view(events)[0].state, "dormant")
        self.assertEqual(view(events)[0].attempts, 1)

    def test_whitelist_prevents_unselected_attempt_and_unbound_outcome(self):
        events = [observe(), control("attempt", 2),
                  control("feedback", 3, outcome="resolved")]
        c, = view(events)
        self.assertEqual((c.state, c.attempts), ("open", 0))
        events.extend((control("activate", 4), control("attempt", 5),
                       control("attempt", 6), control("resolve", 7)))
        c, = view(events)
        self.assertEqual((c.state, c.attempts), ("active", 1))

    def test_longitudinal_replay_duplicate_and_restart(self):
        events = [observe()]
        for i in range(1, 61):
            t = i * 1440  # simulated days, not wall time
            events.extend((observe(f"obs-{i}", t, refs=(f"day-{i}",)),
                           control("activate", t+1), control("attempt", t+2),
                           control("feedback", t+3, outcome="unhelpful")))
        allowed = tuple(f"day-{i}" for i in range(1, 61)) + ("r1",)
        c, = view(events, now=10000000, allowed=allowed)
        recs = json.loads(json.dumps([dataclasses.asdict(e) for e in events]))
        recovered = []
        for rec in recs:
            if rec["opportunity"] is not None:
                rec["opportunity"]["refs"] = tuple(rec["opportunity"]["refs"])
                rec["opportunity"] = Opportunity(**rec["opportunity"])
            recovered.append(ConcernEvent(**rec))
        self.assertEqual(view(recovered + [recovered[-1]], now=10000000, allowed=allowed), (c,))
        self.assertEqual((c.attempts, c.state), (60, "dormant"))
        self.assertGreater(c.priority, 0)
        self.assertLess(c.priority, .12)
        self.assertEqual(view(recovered, now=20000000, allowed=allowed), (c,))

    def test_contradictory_duplicate_and_backdating_fail_closed(self):
        with self.assertRaises(ValueError):
            view([observe(), observe(value=.1)])
        with self.assertRaises(ValueError):
            view([observe(at=3), control("reject", 2)])
        self.assertEqual(view([observe(), observe()]), view([observe()]))

    def test_foreign_scope_and_future_defensive_cut(self):
        # The current view is independent of malformed foreign payloads.
        foreign = ConcernEvent("x", 0, "other", "illegal")
        events = [observe(), foreign, control("reject", 20)]
        self.assertEqual(view(events, 10)[0].state, "open")
        self.assertEqual(view(events, 20)[0].state, "closed")
        self.assertEqual(view([observe(), control("reject", 20),
                               control("reject", 2, ref="backdated")], 10)[0].state, "open")

    def test_id_reuse_across_goals_fails(self):
        with self.assertRaises(ValueError):
            view([observe(), observe("e2", 2, goal="other", refs=("r2",))])

    def test_malformed_events_fail_closed(self):
        for e in (
            ConcernEvent("x", 1, "private", "arbitrary"),
            observe(confidence=float("nan")),
            observe(value=1.01),
            observe(refs=("r1", "r1")),
            control("activate", 1, target="never-seen"),
            ConcernEvent("x", 1, "private", "observe", opportunity(at=2)),
            ConcernEvent("x", 1, "private", "feedback", target="a", outcome="bogus"),
        ):
            with self.subTest(e=e), self.assertRaises(ValueError):
                view([observe(), e])

    def test_equal_goals_across_subjects_not_collapsed(self):
        events = [observe(), observe("e2", 2, id="b", subject="other", refs=("r2",))]
        self.assertEqual(len(view(events)), 2)


class NativeCompetition(unittest.TestCase):
    def test_selected_concern_competes_with_background_native_function(self):
        c, = view([observe()])
        background = other_card("bg", "r2", priority=.05)
        board = select_concerns((c,), allowed_refs={"r1","r2"},
                                other_candidates=(background,), slots=1)
        self.assertEqual(candidate_ids(board), ("care:a",))
        self.assertEqual(board["decisions"]["bg"], "capacity")
        card = board["broadcasts"][0]["cards"][0]
        self.assertEqual(card["body"]["permission"], "internal_candidate_only")

    def test_native_debt_serves_unrelated_low_priority(self):
        c, = view([observe()])
        other = other_card("bg", "r2", priority=.01)
        debt = {}
        served_round = None
        for i in range(1, 10):
            board = select_concerns((c,), allowed_refs={"r1","r2"},
                                    other_candidates=(other,), lane_age=debt, slots=1)
            if candidate_ids(board) == ("bg",):
                served_round = i
                break
            # Mirrors the native acknowledgement update for a completed,
            # usable frame. No debt is added just because the clock ticked.
            debt = {k:min(DEBT_CAP, debt.get(k,0)+1)
                    for k in board["eligible"] if k not in board["served"]}
        self.assertEqual(served_round, 4)

    def test_one_concern_cannot_monopolize_repeated_board_after_activation(self):
        events = [observe(), observe("e2", 2, id="b", goal="low", refs=("r2",), value=.1)]
        board = select_concerns(view(events), allowed_refs={"r1","r2"}, slots=1)
        self.assertEqual(candidate_ids(board), ("care:a",))
        events.append(control("activate", 3))
        board = select_concerns(view(events), allowed_refs={"r1","r2"}, slots=1)
        self.assertEqual(candidate_ids(board), ("care:b",))
        events.append(control("activate", 4, target="b"))
        self.assertFalse(candidate_ids(select_concerns(view(events),
                                  allowed_refs={"r1","r2"}, slots=1)))

    def test_same_evidence_duplicate_vote_native_exclusion(self):
        events = [observe(), observe("e2", 2, id="b", goal="other")]
        board = select_concerns(view(events), allowed_refs={"r1"}, slots=2)
        self.assertEqual(len(candidate_ids(board)), 1)
        self.assertEqual(set(board["decisions"].values()), {"selected", "same_evidence"})

    def test_capacity_and_auth_never_bypassed(self):
        c, = view([observe()])
        self.assertFalse(candidate_ids(select_concerns((c,), allowed_refs={"r1"}, slots=0)))
        self.assertFalse(candidate_ids(select_concerns((c,), allowed_refs={"r1"}, bytes_budget=1)))
        self.assertFalse(candidate_ids(select_concerns((c,), allowed_refs=set(), slots=1)))

    def test_priority_bounded_for_all_extremes(self):
        c, = view([observe(value=1, urgency=1, helpability=1, confidence=1)])
        self.assertEqual(c.priority, 1.0)


if __name__ == "__main__":
    unittest.main()
