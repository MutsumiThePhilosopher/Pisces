"""Two authorized draft keys share text but never share a proven local effect."""

import json
import os
from pathlib import Path
import unittest

from experiments.care_loop.contracts import ConcernEvent
from experiments.care_loop.goal_settlement import GoalReceipt, active_for_effect, elect, project
from experiments.care_loop.intervention import Authority, Fixture, GoalCheck, execute
from experiments.care_loop.test_native_care_effect import NativeCareEffect, SCOPE, SUBJECT
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay, uuid4


FIRST = "prepare_report"
TARGET = "prepare_recap"
BODY = "Draft for the isolated review."
KEYS = {FIRST: "report", TARGET: "recap"}


class MirroredDrafts(Fixture):
    def __init__(self, folder, checks, faults):
        super().__init__(SCOPE, {}, checks, faults=faults)
        self.folder = folder

    def _execute(self, action_id, operation, args):
        before = len(self.effects)
        try:
            return super()._execute(action_id, operation, args)
        finally:
            if len(self.effects) > before:
                effect = self.effects[-1]
                with (self.folder / f"{effect.key}.json").open("x", encoding="utf-8") as stream:
                    stream.write(canonical({"draft": effect.content}) + "\n")


class TargetFixture(NativeCareEffect):
    def study(self, same_text, bind_origin):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        text = {FIRST: BODY if same_text else "Different text for the first draft.", TARGET: BODY}
        checks = {goal: GoalCheck("prepare_draft", KEYS[goal], body) for goal, body in text.items()}
        fixture = MirroredDrafts(folder, checks, faults={"first-draft": "after"})
        record = dict(same_text=same_text, strategy="file_and_origin" if bind_origin else "text_only")

        async def run(journal, inbox, thread):
            bindings, concerns, actions, receipts = [], [], [], []
            admitted, origins = set(), {}
            goal_refs = {}

            async def bind(key, value, segment):
                result = await self.ingest(journal, inbox, thread, key, value, segment)
                bindings.append(result)
                return result.ref

            for goal in (FIRST, TARGET):
                goal_refs[goal] = await bind(f"goal-{goal}", goal, f"goal.{goal}")
                await bind(f"status-{goal}", "pending", f"status.{goal}")
            authority = Authority(SCOPE, frozenset(item.ref for item in bindings), frozenset({"prepare_draft"}),
                                  frozenset(KEYS), 3.0)

            def settled():
                proof_authority = Authority(SCOPE, frozenset(item.ref for item in bindings), authority.operations,
                                            authority.goals, authority.budget)
                visible = self.read(thread, bindings, proof_authority).allowed_refs
                return project(concerns, receipts, scope=SCOPE, now=self.clock(), admitted_receipts=admitted,
                               allowed_refs=visible), visible

            def opportunity_for(goal):
                live = self.read(thread, bindings, authority)
                opportunity = self.evidence_opportunity(live.snapshot, ident=goal, goal_key=f"goal-{goal}",
                                                       status_key=f"status-{goal}")
                self.assertIsNotNone(opportunity)
                return opportunity

            def candidate_for(goal, concern, action_id):
                return self.action(action_id, concern, "prepare_draft", (("key", KEYS[goal]), ("text", text[goal])), 1.0)

            def readback(goal):
                path = f"{KEYS[goal]}.json"
                parent = origins.get(goal)
                with self.open() as runtime:
                    ref = runtime.probe(path, "draft", refs=(parent,) if parent else ())
                    trusted = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                data = trusted["payload"]
                self.assertEqual((trusted["producer"], data["matcher"], data["covered"]), ("observer", "file/v1", True))
                if parent:
                    self.assertEqual(trusted["causal_refs"], [parent])
                return dict(ref=ref, path=data["object"], parents=trusted["causal_refs"], **data["detail"])

            def origin(goal, expected_action):
                effect, = [effect for effect in fixture.effects if effect.action_id == expected_action]
                self.assertEqual(effect.key, KEYS[goal])
                origins[goal] = self.native.append("observation", source="care-c04-fixture",
                                                   content=canonical(dict(action=effect.action_id, key=effect.key)))

            async def offer(goal, proof, name):
                matching_text = proof["exists"] and proof.get("value") == text[goal]
                matching_source = proof["path"] == f"{KEYS[goal]}.json" and origins.get(goal) in proof["parents"]
                admitted_here = matching_text and (matching_source or not bind_origin)
                support = await bind("draft-readback", canonical(proof), f"readback.{name}")
                ref = await bind("goal-outcome", canonical(dict(goal=goal, proof=support)), f"receipt.{name}")
                receipt = GoalReceipt(ref, self.clock(), SCOPE, SUBJECT, goal, "independent_outcome", "completed",
                                      True, (goal_refs[goal], support))
                receipts.append(receipt)
                if admitted_here:
                    admitted.add(ref)
                return receipt, admitted_here

            first = self.elect(thread, bindings, authority, opportunity_for(FIRST), concerns)
            initial = candidate_for(FIRST, first, "first-draft")
            first_result, _ = self.execute_current(thread, bindings, authority, initial, first, fixture, actions, concerns)
            self.assertEqual((first_result.state, first_result.verified), ("unknown", False))
            self.assertEqual(tuple(effect.key for effect in fixture.effects), (KEYS[FIRST],))
            origin(FIRST, initial.id)
            first_read = readback(FIRST)
            exact_receipt, accepted = await offer(FIRST, first_read, "first")
            self.assertTrue(accepted)

            # Expose a legitimate second opportunity before comparing receipt admission.
            target = opportunity_for(TARGET)
            concerns.append(ConcernEvent(uuid4(), self.clock(), SCOPE, "observe", target))
            before, _ = settled()
            self.assertIn(target.id, {concern.id for concern in before.eligible})
            rebound, false_closure = await offer(TARGET, first_read, "wrong-target")
            self.assertEqual(false_closure, same_text and not bind_origin)
            state, allowed = settled()
            statuses = {status.goal: status.state for status in state.statuses}
            self.assertEqual(statuses, {FIRST: "completed", TARGET: "completed" if false_closure else "unknown"})
            self.assertEqual(rebound.ref in admitted, false_closure)
            cards = [card["id"] for group in elect(state, allowed_refs=allowed)["broadcasts"] for card in group["cards"]]
            self.assertEqual(cards, [] if false_closure else ["care:" + target.id])
            if not false_closure:
                concerns.append(ConcernEvent(uuid4(), self.clock(), SCOPE, "activate", target=target.id))
                active = active_for_effect(settled()[0], target.id)
                self.assertIsNotNone(active)
                candidate = candidate_for(TARGET, active, "target-draft")
                result, _ = self.execute_current(thread, bindings, authority, candidate, active, fixture, actions, concerns)
                self.assertEqual((result.state, result.verified), ("succeeded", True))
                origin(TARGET, candidate.id)
            target_read = readback(TARGET)
            self.assertEqual(target_read["exists"], not false_closure)
            if not false_closure:
                self.assertEqual(target_read["value"], BODY)
                _, accepted_target = await offer(TARGET, target_read, "correct-target")
                self.assertTrue(accepted_target)

            previous = settled()[0]
            receipts.append(exact_receipt)
            self.assertEqual(settled()[0], previous)
            again = execute(initial, first, authority, fixture, actions, now=self.clock(), utility_verified=True)
            self.assertEqual((again.state, again.replayed), ("unknown", True))
            late_read = readback(FIRST)
            _, late_accepted = await offer(FIRST, late_read, "late-first")
            self.assertTrue(late_accepted)
            final, allowed = settled()
            self.assertFalse(elect(final, allowed_refs=allowed)["broadcasts"])
            self.assertEqual({item.goal: item.state for item in final.statuses}, {FIRST: "completed", TARGET: "completed"})
            keys = [effect.key for effect in fixture.effects]
            self.assertEqual(keys, [KEYS[FIRST]] if false_closure else [KEYS[FIRST], KEYS[TARGET]])
            self.assertEqual(sum(event.kind == "accepted" for event in actions), len(keys))
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            record.update(first_state=first_result.state, first_readback=first_read, target_readback=target_read,
                          late_readback=late_read, rebound_receipt=rebound.ref, target_closed_before_effect=false_closure,
                          original_action_replayed=again.replayed, admitted_receipts=sorted(admitted),
                          accepted_effect_keys=keys, cold_replay=True)

        self.drive(run)
        return record


class ReceiptTarget(unittest.TestCase):
    def trial(self, same_text, bind_origin):
        fixture = TargetFixture()
        fixture.setUp()
        try:
            result = fixture.study(same_text, bind_origin)
        finally:
            fixture.doCleanups()
        if output := os.environ.get("PISCES_AE_B_RECEIPT_TARGET"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")

    def test_same_text_only(self):
        self.trial(True, False)

    def test_same_text_and_origin(self):
        self.trial(True, True)

    def test_different_text_only(self):
        self.trial(False, False)

    def test_different_text_and_origin(self):
        self.trial(False, True)
