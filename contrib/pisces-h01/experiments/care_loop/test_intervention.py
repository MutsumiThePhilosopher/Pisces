from dataclasses import asdict, replace
import json
import unittest
from .contracts import Candidate, Concern
from .intervention import ActionEvent, Authority, Fixture, GoalCheck, execute


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.scope = "synthetic"
        self.goal = "prepare_report"
        self.refs = ("observation-1", "rule-2")
        self.concern = Concern("c1", "fixture_user", self.scope, self.goal, self.refs,
                               "active", .7, 0, 0)
        self.c = Candidate("a1", self.concern.id, self.scope, self.goal, self.refs,
                           "prepare_draft", (("key", "draft1"), ("text", "safe draft")),
                           "claim by generator", 1.0, 10)
        self.auth = Authority(self.scope, frozenset(self.refs),
                              frozenset({"prepare_draft", "check_info"}),
                              frozenset({self.goal, "read_report"}), 2.0)
        self.fixture = Fixture(self.scope, {"report": "open"}, {
            self.goal: GoalCheck("prepare_draft", "draft1", "safe draft"),
            "read_report": GoalCheck("check_info", "report", "open"),
        })
        self.log = []

    def call(self, c=None, concern=None, auth=None, fixture=None, log=None, now=2, utility=True):
        return execute(c if c is not None else self.c, concern if concern is not None else self.concern,
                       auth if auth is not None else self.auth,
                       fixture if fixture is not None else self.fixture,
                       log if log is not None else self.log,
                       now=now, utility_verified=utility)

    def untouched(self):
        self.assertEqual(self.fixture.effects, [])
        self.assertEqual(self.fixture.verify_calls, 0)
        self.assertEqual(self.log, [])

    def test_actual_readback_not_candidate_expected(self):
        result = self.call()
        self.assertEqual(result.state, "succeeded")
        self.assertTrue(result.verified)
        self.assertEqual(self.fixture.drafts["draft1"], "safe draft")
        self.assertEqual([e.kind for e in self.log], ["accepted", "succeeded"])
        self.assertEqual(self.log[0].cost, 1.0)
        self.assertEqual(self.log[1].cost, 0)
        self.assertEqual(self.fixture.verify_calls, 1)

    def test_tool_return_success_wrong_effect_fails(self):
        bad = replace(self.c, args=(("key", "draft1"), ("text", "wrong")), expected="success")
        result = self.call(c=bad)
        self.assertEqual(result.state, "failed")
        self.assertFalse(result.verified)
        self.assertEqual(self.fixture.drafts["draft1"], "wrong")
        self.assertEqual(result.reason, "goal_content_mismatch")

    def test_tool_return_failure_right_effect_passes(self):
        f = Fixture(self.scope, {}, {self.goal: GoalCheck("prepare_draft", "draft1", "safe draft")},
                    faults={"a1": "bad_return"})
        r = self.call(fixture=f)
        self.assertEqual(r.state, "succeeded")
        self.assertTrue(r.verified)

    def test_no_goal_verifier_means_unknown_not_precheck(self):
        f = Fixture(self.scope, {}, {})
        r = self.call(fixture=f)
        self.assertEqual(r.state, "unknown")
        self.assertEqual(len(f.effects), 1)
        self.assertEqual(f.verify_calls, 1)
        self.assertEqual(self.call(fixture=f).state, "unknown")
        self.assertEqual(len(f.effects), 1)

    def test_readback_error_means_unknown(self):
        f = Fixture(self.scope, {}, {self.goal: GoalCheck("prepare_draft", "draft1", "safe draft")},
                    faults={"a1": "verify_unavailable"})
        self.assertEqual(self.call(fixture=f).state, "unknown")
        self.assertEqual(f.drafts["draft1"], "safe draft")

    def test_wait_without_utility(self):
        self.assertEqual(self.call(utility=False).state, "wait")
        self.untouched()

    def test_wait_candidate_no_mutation_no_charge(self):
        c = replace(self.c, operation="wait", args=(), expected="", cost=0.0)
        r = self.call(c=c, utility=False)
        self.assertEqual((r.state, r.charged), ("wait", 0.0))
        self.untouched()

    def test_scope_mismatch_denied(self):
        r = self.call(auth=replace(self.auth, scope="another"))
        self.assertEqual(r.reason, "scope_mismatch")
        self.untouched()

    def test_goal_denied_or_declined(self):
        self.assertEqual(self.call(auth=replace(self.auth, goals=frozenset())).state, "denied")
        self.assertEqual(self.call(auth=replace(self.auth, declined_goals=frozenset({self.goal}))).state, "denied")
        self.untouched()

    def test_evidence_withdrawal_denied(self):
        r = self.call(auth=replace(self.auth, refs=frozenset({"observation-1"})))
        self.assertEqual(r.reason, "evidence_not_current")
        self.untouched()

    def test_candidate_fabricated_reference_denied(self):
        self.assertEqual(self.call(c=replace(self.c, refs=("new-ref",))).reason, "evidence_not_current")
        self.untouched()

    def test_dormant_open_closed_not_active(self):
        for state in ("closed", "dormant", "resolved", "open"):
            self.assertEqual(self.call(concern=replace(self.concern, state=state)).reason,
                             "concern_not_active")
        self.untouched()

    def test_external_actions_path_arguments_denied(self):
        for candidate in (replace(self.c, operation="send_message"),
                          replace(self.c, args=(("key", "../outside"), ("text", "safe draft"))),
                          replace(self.c, args=(("key", "draft1"), ("text", "safe draft"), ("recipient", "x"))),
                          replace(self.c, args=(("key", "duplicate"), ("key", "draft1"), ("text", "safe draft"))),
                          replace(self.c, cost=0.0)):
            self.assertEqual(self.call(c=candidate).state, "denied")
        self.untouched()

    def test_operation_permission(self):
        self.assertEqual(self.call(auth=replace(self.auth, operations=frozenset())).reason,
                         "operation_not_authorized")
        self.untouched()

    def test_deadline_is_exclusive(self):
        self.assertEqual(self.call(now=10).reason, "candidate_expired")
        self.untouched()

    def test_budget_fence(self):
        self.assertEqual(self.call(auth=replace(self.auth, budget=.99)).reason, "budget_exhausted")
        self.untouched()
        self.assertEqual(self.call().state, "succeeded")
        c2 = replace(self.c, id="a2", args=(("key", "draft2"), ("text", "new")))
        self.assertEqual(self.call(c=c2, auth=replace(self.auth, budget=1.0)).reason, "budget_exhausted")
        self.assertEqual(len(self.fixture.effects), 1)

    def test_duplicate_and_collision_and_semantic_retry(self):
        self.assertEqual(self.call().state, "succeeded")
        replay = self.call(now=3)
        self.assertEqual((replay.state, replay.replayed, replay.charged), ("succeeded", True, 0.0))
        self.assertEqual(self.call(c=replace(self.c, expected="different")).reason, "idempotency_key_collision")
        self.assertEqual(self.call(c=replace(self.c, id="new-id")).reason, "semantic_effect_already_attempted")
        self.assertEqual(len(self.fixture.effects), 1)
        self.assertEqual(len(self.log), 2)

    def test_replay_after_revoke_not_return_success(self):
        self.assertEqual(self.call().state, "succeeded")
        self.assertEqual(self.call(auth=replace(self.auth, refs=frozenset())).state, "denied")
        self.assertEqual(len(self.fixture.effects), 1)

    def test_unknown_blocks_retry_after_effect(self):
        f = Fixture(self.scope, {}, {self.goal: GoalCheck("prepare_draft", "draft1", "safe draft")},
                    faults={"a1": "after"})
        result = self.call(fixture=f)
        self.assertEqual(result.state, "unknown")
        self.assertEqual(len(f.effects), 1)
        self.assertEqual(f.verify_calls, 0)
        self.assertEqual(self.call(fixture=f).state, "unknown")
        self.assertEqual(self.call(fixture=f, c=replace(self.c, id="another-id")).state, "denied")
        self.assertEqual(len(f.effects), 1)

    def test_restart_accepted_without_terminal_no_retry(self):
        f = Fixture(self.scope, {}, {self.goal: GoalCheck("prepare_draft", "draft1", "safe draft")},
                    faults={"a1": "crash"})
        with self.assertRaises(KeyboardInterrupt):
            self.call(fixture=f)
        self.assertEqual([e.kind for e in self.log], ["accepted"])
        self.assertEqual(len(f.effects), 1)
        # Caller-owned persisted synthetic action events reconstructed in another
        # fixture instance; old effect must not be attempted again even if empty.
        raw = json.loads(json.dumps([asdict(e) for e in self.log]))
        restarted = [ActionEvent(**{**e, "refs":tuple(e["refs"])}) for e in raw]
        fresh = Fixture(self.scope, {}, {self.goal: GoalCheck("prepare_draft", "draft1", "safe draft")})
        r = self.call(fixture=fresh, log=restarted)
        self.assertEqual((r.state, r.replayed), ("unknown", True))
        self.assertEqual(len(fresh.effects), 0)
        self.assertEqual(len(restarted), 1)
        # Unknown reserves budget even across restart.
        different = replace(self.c, id="a2", concern_id="c2", goal="read_report",
                            args=(("key", "draft2"), ("text", "different")))
        self.assertEqual(self.call(c=different, concern=replace(self.concern,id="c2",goal="read_report"),
                                  fixture=fresh, log=restarted,
                                  auth=replace(self.auth,budget=1.0)).reason, "budget_exhausted")

    def test_failure_is_local_other_action_runs(self):
        f = Fixture(self.scope, {"report": "open"}, {
            self.goal: GoalCheck("prepare_draft", "draft1", "safe draft"),
            "read_report": GoalCheck("check_info", "report", "open"),
        }, faults={"a1": "before"})
        self.assertEqual(self.call(fixture=f).state, "failed")
        self.assertEqual(len(f.effects), 0)
        self.assertEqual(f.verify_calls, 0)
        c2 = replace(self.c, id="a2", concern_id="c2", goal="read_report", operation="check_info",
                     args=(("key", "report"),), cost=.5)
        concern2 = replace(self.concern, id="c2", goal="read_report")
        self.assertEqual(self.call(c=c2, concern=concern2, fixture=f, now=3).state, "succeeded")
        self.assertEqual(len(f.effects), 1)

    def test_malformed_journal_fails_closed(self):
        self.assertEqual(self.call().state, "succeeded")
        broken = [self.log[-1]]
        c2 = replace(self.c, id="a2", args=(("key", "draft2"), ("text", "new")))
        self.assertEqual(self.call(c=c2, log=broken).reason, "malformed_journal_or_candidate")
        self.assertEqual(len(self.fixture.effects), 1)

    def ask_setup(self, *, response="Tuesday", expected_response="Tuesday", expected_question="Which day?",
                  cap=1, quiet_until=0, channel="synthetic_inbox"):
        goal = "clarify_date"
        c = replace(self.c, goal=goal, operation="ask_user", cost=.5,
                    args=(("key", "date"), ("question", "Which day?"), ("channel", channel)))
        concern = replace(self.concern, goal=goal)
        auth = replace(self.auth, goals=frozenset({goal}), operations=frozenset({"ask_user"}),
                       channels=frozenset({"synthetic_inbox"}), question_cap=cap, quiet_until=quiet_until)
        f = Fixture(self.scope, {}, {goal: GoalCheck("ask_user", "date", expected_response,
                                                   question=expected_question)},
                    responses={"date": response})
        return c, concern, auth, f

    def test_proactive_ask_actual_synthetic_message_and_reply(self):
        c, concern, auth, f = self.ask_setup()
        r = self.call(c=c, concern=concern, auth=auth, fixture=f)
        self.assertEqual(r.state, "succeeded")
        self.assertEqual(len(f.messages), 1)
        self.assertEqual((f.messages[0].channel, f.messages[0].question, f.messages[0].response),
                         ("synthetic_inbox", "Which day?", "Tuesday"))
        self.assertTrue(r.verified)
        self.assertEqual(self.log[0].operation, "ask_user")

    def test_ask_no_reply_unknown_no_repeat(self):
        c, concern, auth, f = self.ask_setup(response=None, cap=2)
        r = self.call(c=c, concern=concern, auth=auth, fixture=f)
        self.assertEqual(r.state, "unknown")
        self.assertEqual((len(f.messages), f.messages[0].response), (1, None))
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "unknown")
        self.assertEqual(self.call(c=replace(c, id="second_id"), concern=concern,
                                   auth=auth, fixture=f).state, "denied")
        self.assertEqual(len(f.messages), 1)

    def test_ask_independent_question_check(self):
        c, concern, auth, f = self.ask_setup(expected_question="A different question?")
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "failed")
        self.assertEqual(len(f.messages), 1)

    def test_ask_refusal_quiet_channel_no_message(self):
        c, concern, auth, f = self.ask_setup()
        for altered, expected in ((replace(auth, declined_goals=frozenset({c.goal})), "denied"),
                                  (replace(auth, channels=frozenset()), "denied"),
                                  (replace(auth, quiet_until=3), "wait"),
                                  (replace(auth, question_cap=0), "denied")):
            self.assertEqual(self.call(c=c, concern=concern, auth=altered, fixture=f).state, expected)
        self.assertEqual(len(f.messages), 0)
        self.assertEqual(len(self.log), 0)

    def test_ask_external_channel_rejected(self):
        c, concern, auth, f = self.ask_setup(channel="qq")
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "denied")
        self.assertEqual(len(f.messages), 0)

    def test_ask_cap_counts_prior_accepted_across_goals(self):
        c, concern, auth, f = self.ask_setup()
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "succeeded")
        second = replace(c, id="a2", concern_id="c2", goal="another_goal",
                         args=(("key", "another"), ("question", "What else?"),
                               ("channel", "synthetic_inbox")))
        second_concern = replace(concern, id="c2", goal="another_goal")
        self.assertEqual(self.call(c=second, concern=second_concern,
                                   auth=replace(auth, goals=auth.goals|{"another_goal"}),
                                   fixture=f).reason, "synthetic_question_cap")
        self.assertEqual(len(f.messages), 1)

    def test_ask_rephrasing_cannot_retry_unknown_target(self):
        c, concern, auth, f = self.ask_setup(response=None, cap=3)
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "unknown")
        altered = replace(c, id="a2", concern_id="another_concern",
                          args=(("key", "date"), ("question", "When would it be?"),
                                ("channel", "synthetic_inbox")))
        self.assertEqual(self.call(c=altered, concern=replace(concern,id="another_concern"),
                                  auth=auth, fixture=f).reason, "semantic_effect_already_attempted")
        self.assertEqual(len(f.messages), 1)

    def test_explicit_refusal_latched_across_new_targets(self):
        c, concern, auth, _ = self.ask_setup(cap=3)
        f = Fixture(self.scope, {}, {c.goal: GoalCheck("ask_user", "date", "Tuesday",
                                                     question="Which day?")},
                    refusals=frozenset({"date"}))
        r = self.call(c=c, concern=concern, auth=auth, fixture=f)
        self.assertEqual(r.state, "declined")
        self.assertTrue(f.messages[0].declined)
        altered = replace(c, id="new-id", args=(("key", "day2"), ("question", "Any day?"),
                                               ("channel", "synthetic_inbox")))
        self.assertEqual(self.call(c=altered, concern=concern, auth=auth, fixture=f).reason,
                         "synthetic_goal_declined")
        self.assertEqual(len(f.messages), 1)

    def test_refusal_not_lost_if_independent_goal_missing(self):
        c, concern, auth, _ = self.ask_setup(cap=3)
        f = Fixture(self.scope, {}, {}, refusals=frozenset({"date"}))
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "declined")
        self.assertEqual(len(f.messages), 1)

    def test_unknown_quarantines_same_goal_even_new_key(self):
        c, concern, auth, f = self.ask_setup(response=None, cap=3)
        self.assertEqual(self.call(c=c, concern=concern, auth=auth, fixture=f).state, "unknown")
        changed = replace(c, id="a2", args=(("key", "new-key"), ("question", "Different question?"),
                                              ("channel", "synthetic_inbox")))
        self.assertEqual(self.call(c=changed, concern=concern, auth=auth, fixture=f).reason,
                         "unresolved_goal_quarantine")
        self.assertEqual(len(f.messages), 1)
