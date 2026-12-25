"""Run with the pinned Care R6 checkout as the import and fixture root."""
import json
import os
from pathlib import Path
import unittest

from experiments.care_c021.contracts import Episode
from experiments.care_c021.utility import Feedback
from experiments.care_loop.compose import propose
from experiments.care_loop.concerns import reduce
from experiments.care_loop.goal_settlement import GoalReceipt, project
from experiments.care_loop.inquiry import consume_synthetic_answer, propose_inquiry
from experiments.care_loop.intervention import Authority, Fixture, GoalCheck
from experiments.care_loop.native_projection import read_native_projection, select_with_native
from experiments.care_loop.pilot import Affordance, pulse
from experiments.care_loop.test_native_care_effect import NativeCareEffect
from pisces_h01.continuity.journal import replay


SUBJECT = "fixture-owner"
SCOPE = "care-effect"
GOAL = "g0"
FIELD = "b"
QUESTION = "Could you clarify the current value of b?"
QUESTION_KEY = "q-3e23e8160039594a33894f65"
DRAFT_TEXT = "suggested alternative"
DRAFT = Affordance(GOAL, "prepare_draft", (("key", "note"), ("text", DRAFT_TEXT)), "draft ready", 1.0)
HELP_CHECK = GoalCheck("prepare_draft", "note", DRAFT_TEXT)


class NativeInquiry(NativeCareEffect):
    def exercise(self, mode):
        evidence = {"mode": mode}

        async def run(journal, inbox, thread):
            bindings, concern_log, action_log = [], [], []
            decisions = []

            async def add(key, val, segment):
                row = await self.ingest(journal, inbox, thread, key, val, segment)
                bindings.append(row)
                return row.ref

            for i in range(5):
                for k in range(5):
                    await add(f"history-{i}-{k}", json.dumps([f"v{i}", f"v{k}", i != k]), f"history.{i}.{k}")
            for i, facts in enumerate(([['a', 'v0']], [['a', 'v0']], [['a', 'v0'], ['b', 'v1']],
                                       [['a', 'v0'], ['b', 'v1']])):
                await add(f"feedback-{i}", json.dumps(facts), f"feedback.{i}")
            goal = await add("goal", GOAL, "goal")
            await add("a", "v0", "current.a")
            value = {"known_clear": "v0", "known_obstacle": "v1", "completed": "v1"}.get(mode)
            await add(FIELD, value, "current.b")

            def native():
                return read_native_projection(self.control, bindings=bindings, subject=SUBJECT,
                            scope=SCOPE, thread=thread, now=self.clock(), allowed_refs={item.ref for item in bindings})

            def inputs():
                view = native()
                episodes, feedback, current = [], [], []
                for row in view.snapshot.visible_events:
                    if row.key.startswith("history-"):
                        a, b, obstacle = json.loads(row.value)
                        episodes.append(Episode(row.ref, SCOPE, (("a", a), ("b", b)), GOAL, obstacle))
                    if row.key.startswith("feedback-"):
                        facts = tuple(map(tuple, json.loads(row.value)))
                        feedback.append(Feedback(row.ref, SCOPE, GOAL, facts, True))
                    if row.key in ("goal", "a", "b"):
                        current.append(row)
                self.assertEqual(len(episodes), 25)
                self.assertEqual(len(feedback), 4)
                self.assertEqual(view.allowed_refs, {item.ref for item in bindings})
                self.assertEqual(view.frontier, journal.frontier)
                return current, episodes, feedback, view.allowed_refs

            def inquire():
                current, episodes, feedback, allowed = inputs()
                return propose_inquiry(current, episodes, feedback, subject=SUBJECT, scope=SCOPE,
                                now=self.clock(), goal_key="goal", allowed_refs=allowed)

            def compose():
                current, episodes, feedback, allowed = inputs()
                return propose(current, episodes, feedback, subject=SUBJECT, scope=SCOPE,
                               now=self.clock(), goal_key="goal", allowed_refs=allowed, engine="partition")

            def run_pulse(opportunity, offer, fixture, receipt=None):
                allowed = native().allowed_refs
                authority = Authority(SCOPE, allowed, frozenset({"ask_user", "prepare_draft"}),
                                      frozenset({GOAL}), 2.0, channels=frozenset({"synthetic_inbox"}), question_cap=1)

                def choose(concerns, **options):
                    if receipt:
                        view = project(concern_log, (receipt,), scope=SCOPE, now=self.clock(),
                                       admitted_receipts={receipt.ref}, allowed_refs=allowed)
                        status, = view.statuses
                        self.assertEqual(status.state, "completed")
                        concerns = view.eligible
                    projected, board = select_with_native(self.control, bindings=bindings,
                                       subject=SUBJECT, scope=SCOPE, thread=thread, now=self.clock(),
                                       concerns=concerns, **options)
                    self.assertEqual(projected.allowed_refs, allowed)
                    return board

                board, result = pulse(opportunity, (offer,), concern_log, action_log, authority, fixture,
                                      now=self.clock(), board_selector=choose)
                decisions.append(dict(selected=sorted(k for k, v in board["decisions"].items() if v == "selected"),
                                      outcome=result.state if result else None))
                return result

            drafts = Fixture(SCOPE, {}, {GOAL: HELP_CHECK})
            asked = None
            question = inquire()
            if mode in ("answered", "silent", "declined"):
                self.assertIsNotNone(question)
                self.assertEqual(question.discriminator.key, FIELD)
                reply = "v1" if mode == "answered" else None
                ask_check = GoalCheck("ask_user", QUESTION_KEY, "v1", QUESTION)
                asked = Fixture(SCOPE, {}, {GOAL: ask_check}, responses={QUESTION_KEY: reply},
                                refusals=frozenset({QUESTION_KEY}) if mode == "declined" else frozenset())
                answer_result = run_pulse(question.opportunity, question.offer, asked)
                expected = {"answered": "succeeded", "silent": "unknown", "declined": "declined"}
                self.assertEqual(answer_result.state, expected[mode])
                self.assertEqual(len(asked.messages), 1)
                self.assertEqual(asked.messages[0].question, QUESTION)
                answer = consume_synthetic_answer(question, answer_result, asked, subject=SUBJECT, scope=SCOPE,
                                     at=self.clock()+1, allowed_action_ids={answer_result.action_id})
                if mode == "answered":
                    self.assertEqual(answer.value, "v1")
                    evidence["verified_answer_ref"] = await add(answer.key, answer.value, "verified.answer")
                    self.assertIsNone(inquire())
                else:
                    self.assertIsNone(answer)
                    await add(FIELD, None, "still.unknown")
                    again = inquire()
                    if again:
                        run_pulse(again.opportunity, again.offer, asked)
                    self.assertEqual(len(asked.messages), 1)
                    self.assertEqual(len(asked.effects), 1)
                    if mode == "declined":
                        c, = reduce(concern_log, SCOPE, self.clock(), native().allowed_refs)
                        self.assertEqual(c.state, "closed")
                evidence.update(question_state=answer_result.state, question_action=answer_result.action_id,
                                verified_answer=answer is not None, question_verified=answer_result.verified)
            else:
                self.assertIsNone(question)

            next_step = compose()
            if mode in ("answered", "known_obstacle", "completed"):
                self.assertEqual(next_step.finding.status, "obstacle")
                self.assertIsNotNone(next_step.opportunity)
                receipt = None
                if mode == "completed":
                    # The host admits a typed receipt tied to an actual signed local input.
                    ref = await add("goal-outcome", "completed", "independent.outcome")
                    receipt = GoalReceipt(ref, self.clock(), SCOPE, SUBJECT, GOAL,
                                         "independent_outcome", "completed", True, (goal,))
                result = run_pulse(next_step.opportunity, DRAFT, drafts, receipt)
                if mode == "completed":
                    self.assertIsNone(result)
                    self.assertFalse(drafts.effects)
                    self.assertFalse(decisions[-1]["selected"])
                    evidence["verified_completion_ref"] = ref
                else:
                    self.assertTrue(result.verified)
                    self.assertEqual(result.state, "succeeded")
                    self.assertEqual(drafts.drafts, {"note": DRAFT_TEXT})
                    self.assertEqual(len(drafts.effects), 1)
                    evidence["draft_action"] = result.action_id
            else:
                self.assertIsNone(next_step.opportunity)
                self.assertFalse(drafts.effects)

            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            accepted = [entry for entry in action_log if entry.kind == "accepted"]
            self.assertEqual(len({entry.effect_key for entry in accepted}), len(accepted))
            self.assertEqual(len(accepted), (len(asked.messages) if asked else 0) + len(drafts.effects))
            evidence.update(drafts=len(drafts.effects), questions=len(asked.messages) if asked else 0,
                            charged=sum(entry.cost for entry in accepted), decisions=decisions,
                            action_status=[entry.kind for entry in action_log], native_sources=len(bindings),
                            cold_replay=True)

        self.drive(run)
        if path := os.environ.get("PISCES_AE_B_INQUIRY_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_answered(self):
        self.exercise("answered")

    def test_silent(self):
        self.exercise("silent")

    def test_declined(self):
        self.exercise("declined")

    def test_known_clear(self):
        self.exercise("known_clear")

    def test_known_obstacle(self):
        self.exercise("known_obstacle")

    def test_completed(self):
        self.exercise("completed")


def load_tests(loader, _standard, _pattern):
    return unittest.TestSuite(NativeInquiry(name) for name in loader.getTestCaseNames(NativeInquiry)
                              if name not in NativeCareEffect.__dict__)
