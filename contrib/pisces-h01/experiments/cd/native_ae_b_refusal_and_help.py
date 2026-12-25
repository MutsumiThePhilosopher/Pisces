"""Exercise Care refusal and independent assistance over fresh signed inputs."""

from dataclasses import replace
import json
import os
from pathlib import Path

from experiments.care_loop.concerns import reduce
from experiments.care_loop.intervention import Authority, Fixture, GoalCheck
from experiments.care_loop.native_projection import select_with_native
from experiments.care_loop.pilot import Affordance, pulse
from experiments.care_loop.test_native_care_effect import NativeCareEffect, SCOPE, SUBJECT
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay

from native_ae_b_receipt_target import MirroredDrafts


ASK = "update_departure"
ALTERNATE = "review_departure"
HELP = "prepare_summary"
FIELD = "departure-date"
QUESTION = "Which date is the departure?"
REFORMULATED = "Could you give the departure date?"
ANSWER = "Thursday"
BODY = "Independent summary draft for the isolated fixture."
OPS = frozenset({"ask_user", "prepare_draft"})


def question(goal, words):
    return Affordance(goal, "ask_user", (("key", FIELD), ("question", words), ("channel", "synthetic_inbox")),
                      "independently read answer", .5)


class RefusalAndHelp(NativeCareEffect):
    def exercise(self, declined):
        evidence = {"declined": declined}

        async def run(journal, inbox, thread):
            bindings, concerns, actions = [], [], []
            folder = self.native.work / self.control.cfg["probe_dir"]
            folder.mkdir()
            inquiry = Fixture(SCOPE, {}, {ASK: GoalCheck("ask_user", FIELD, ANSWER, QUESTION)},
                              responses={FIELD: ANSWER}, refusals=frozenset({FIELD}) if declined else frozenset())
            draft = MirroredDrafts(folder, {HELP: GoalCheck("prepare_draft", "summary", BODY)}, faults={})
            goal_ids = frozenset({ASK, ALTERNATE, HELP})

            async def bind(key, value, segment, **revision):
                item = await self.ingest(journal, inbox, thread, key, value, segment, **revision)
                bindings.append(item)
                return item.ref

            def projected():
                policy = Authority(SCOPE, frozenset(item.ref for item in bindings), OPS, goal_ids, 3.,
                                   channels=frozenset({"synthetic_inbox"}), question_cap=3)
                native = self.read(thread, bindings, policy)
                self.assertEqual(native.frontier, journal.frontier)
                return native, replace(policy, refs=native.allowed_refs)

            def proceed(goal, ident, offer, fixture):
                native, authority = projected()
                opportunity = self.evidence_opportunity(native.snapshot, ident=ident, goal_key=f"goal-{goal}",
                                                        status_key=f"status-{goal}")
                self.assertIsNotNone(opportunity)

                def select(items, **options):
                    live, board = select_with_native(self.control, bindings=bindings, subject=SUBJECT, scope=SCOPE,
                                                     thread=thread, now=self.clock(), concerns=items, **options)
                    self.assertEqual(live.allowed_refs, native.allowed_refs)
                    return board

                board, result = pulse(opportunity, (offer,), concerns, actions, authority, fixture,
                                      now=self.clock(), board_selector=select)
                selected = [key for key, decision in board["decisions"].items() if decision == "selected"]
                return result, selected

            async def introduce(goal):
                await bind(f"goal-{goal}", goal, f"goal.{goal}")
                return await bind(f"status-{goal}", "pending", f"status.{goal}")

            initial_ref = await introduce(ASK)
            initial, selected = proceed(ASK, "original-concern", question(ASK, QUESTION), inquiry)
            self.assertEqual(selected, ["care:original-concern"])
            self.assertEqual(initial.state, "declined" if declined else "succeeded")
            first, = inquiry.messages
            self.assertEqual((first.question, first.declined, first.response),
                             (QUESTION, declined, None if declined else ANSWER))

            retired = await bind(f"status-{ASK}", "pending", f"status.{ASK}",
                                 revision=2, phase="deleted", coverage="missing")
            replacement = await bind(f"status-{ASK}", "pending", f"fresh.{ASK}")
            native, _ = projected()
            self.assertNotIn(initial_ref, native.allowed_refs)
            self.assertIn(replacement, native.allowed_refs)
            same_goal, same_selection = proceed(ASK, "renamed-concern", question(ASK, REFORMULATED), inquiry)
            if declined:
                self.assertIsNone(same_goal)
                self.assertEqual(same_selection, [])
            else:
                self.assertEqual(same_selection, ["care:original-concern"])
                self.assertEqual((same_goal.state, same_goal.reason), ("denied", "semantic_effect_already_attempted"))

            await introduce(ALTERNATE)
            same_target, alternate_selection = proceed(ALTERNATE, "alternate-goal", question(ALTERNATE, REFORMULATED), inquiry)
            self.assertEqual(alternate_selection, ["care:alternate-goal"])
            self.assertEqual((same_target.state, same_target.reason), ("denied", "semantic_effect_already_attempted"))
            self.assertEqual(inquiry.messages, [first])

            await introduce(HELP)
            separate, help_selection = proceed(
                HELP, "separate-goal", Affordance(HELP, "prepare_draft", (("key", "summary"), ("text", BODY)),
                                                  "independent draft", 1.), draft,
            )
            self.assertEqual(help_selection, ["care:separate-goal"])
            self.assertEqual((separate.state, separate.verified), ("succeeded", True))
            effect, = draft.effects
            self.assertEqual((effect.action_id, effect.key), (separate.action_id, "summary"))
            origin = self.native.append("observation", source="care-c04-fixture",
                                        content=canonical(dict(action=effect.action_id, key=effect.key)))
            self.clock.advance(1)
            with self.open() as runtime:
                readback = runtime.probe("summary.json", "draft", refs=(origin,))
                entry = events.verify(self.control, runtime.store.adapter.original(runtime.db, readback))
            self.assertEqual((entry["producer"], entry["causal_refs"], entry["payload"]["covered"]),
                             ("observer", [origin], True))
            self.assertEqual(entry["payload"]["detail"]["value"], BODY)
            accepted = [action for action in actions if action.kind == "accepted"]
            self.assertEqual([action.operation for action in accepted], ["ask_user", "prepare_draft"])
            self.assertEqual(sum(action.cost for action in accepted), 1.5)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            terminal = {item.goal: item.state for item in reduce(concerns, SCOPE, self.clock(), projected()[0].allowed_refs)}
            self.assertEqual(terminal[HELP], "resolved")
            evidence.update(first=initial.state, first_action=initial.action_id, retired=retired,
                            retired_ref=initial_ref, replacement=replacement, same_goal_selected=same_selection,
                            same_goal_reason=same_goal.reason if same_goal else "not_elected",
                            same_target_reason=same_target.reason, help_action=effect.action_id, origin=origin,
                            readback=readback, draft=entry["payload"]["detail"]["value"],
                            terminal=terminal, questions=len(inquiry.messages), drafts=len(draft.effects),
                            charged=sum(action.cost for action in accepted), cold_replay=True)

        self.drive(run)
        if output := os.environ.get("PISCES_AE_B_REFUSAL_HELP"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_declined_stays_quiet_and_unrelated_help_continues(self):
        self.exercise(True)

    def test_answered_target_is_not_asked_again(self):
        self.exercise(False)
