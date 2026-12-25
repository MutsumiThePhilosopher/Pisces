"""A late signed readback does not renew authority for an already attempted draft."""

from dataclasses import replace
import json
import os
from pathlib import Path

from experiments.care_loop.goal_settlement import GoalReceipt, elect, project
from experiments.care_loop.intervention import Authority, GoalCheck
from experiments.care_loop.test_native_care_effect import NativeCareEffect, SCOPE, SUBJECT
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay

from native_ae_b_receipt_target import MirroredDrafts


GOAL = "prepare_report"
OPERATION = "prepare_draft"
BODY = "Draft for the late-proof review."


class LateProofAuthority(NativeCareEffect):
    def exercise(self, withdrawn):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        evidence = dict(withdrawn=withdrawn)

        async def run(journal, inbox, thread):
            bindings, concerns, actions = [], [], []

            async def bind(key, value, *, revision=1, phase="final"):
                item = await self.ingest(journal, inbox, thread, key, value, key, revision=revision, phase=phase,
                                         coverage="missing" if phase == "deleted" else "covered")
                bindings.append(item)
                return item

            goal = await bind("goal", GOAL)
            status = await bind("status", "pending")
            permission = await bind("operation", OPERATION)
            audit = await bind("unrelated", "Independent audit marker.")
            scope = Authority(SCOPE, frozenset(x.ref for x in bindings), frozenset({OPERATION}), frozenset({GOAL}), 2.)

            def view():
                return self.read(thread, bindings, replace(scope, refs=frozenset(x.ref for x in bindings)))

            def authority():
                visible = view().allowed_refs
                return replace(scope, refs=scope.refs & visible,
                               operations=scope.operations if permission.ref in visible else frozenset())

            initial_authority = authority()
            opportunity = self.evidence_opportunity(view().snapshot, ident="late-proof", goal_key="goal", status_key="status")
            self.assertIsNotNone(opportunity)
            concern = self.elect(thread, bindings, initial_authority, opportunity, concerns)
            candidate = self.action("late-draft", concern, OPERATION, (("key", "report"), ("text", BODY)), 1.)
            fixture = MirroredDrafts(folder, {GOAL: GoalCheck(OPERATION, "report", BODY)}, faults={candidate.id: "after"})
            first, _ = self.execute_current(thread, bindings, initial_authority, candidate, concern, fixture, actions, concerns)
            self.assertEqual((first.state, first.charged), ("unknown", 1.))
            effect, = fixture.effects
            self.assertEqual((effect.action_id, effect.key), (candidate.id, "report"))
            origin = self.native.append("observation", source="care-c04-fixture",
                                        content=canonical(dict(action=effect.action_id, key=effect.key)))

            removed = {"unrelated": audit, "status": status, "operation": permission}[withdrawn]
            deletion = await bind(removed.sample.key, removed.sample.value, revision=2, phase="deleted")
            after = authority()
            self.assertNotIn(removed.ref, view().allowed_refs)
            self.assertEqual(OPERATION in after.operations, withdrawn != "operation")
            self.assertEqual(status.ref in after.refs, withdrawn != "status")

            self.clock.advance(1)
            with self.open() as runtime:
                observed = runtime.probe("report.json", "draft", refs=(origin,))
                raw = events.verify(self.control, runtime.store.adapter.original(runtime.db, observed))
            self.assertEqual((raw["producer"], raw["causal_refs"], raw["payload"]["object"], raw["payload"]["covered"]),
                             ("observer", [origin], "report.json", True))
            self.assertEqual(raw["payload"]["detail"]["value"], BODY)
            proof = await bind("draft-readback", canonical(dict(observation=observed, action=effect.action_id)))
            source = await bind("independent-receipt", canonical(dict(goal=GOAL, proof=proof.ref)))
            receipt = GoalReceipt(source.ref, self.clock(), SCOPE, SUBJECT, GOAL, "independent_outcome", "completed",
                                  True, (goal.ref, status.ref, proof.ref))
            visible = view().allowed_refs
            projection = project(concerns, [receipt], scope=SCOPE, now=self.clock(),
                                 admitted_receipts={source.ref}, allowed_refs=visible)
            result, = projection.statuses
            self.assertEqual(result.state, "unknown" if withdrawn == "status" else "completed")
            self.assertFalse(elect(projection, allowed_refs=visible)["broadcasts"])

            replayed, _ = self.execute_current(thread, bindings, authority(), candidate, concern, fixture, actions, concerns)
            retry = replace(candidate, id="second-attempt")
            repeated, _ = self.execute_current(thread, bindings, authority(), retry, concern, fixture, actions, concerns)
            if withdrawn == "unrelated":
                self.assertEqual((replayed.state, replayed.replayed), ("unknown", True))
                self.assertEqual(repeated.reason, "semantic_effect_already_attempted")
            else:
                reason = "operation_not_authorized" if withdrawn == "operation" else "evidence_not_current"
                self.assertEqual((replayed.state, replayed.reason, repeated.reason), ("denied", reason, reason))
            self.assertEqual(repeated.state, "denied")
            self.assertEqual((len(fixture.effects), len(fixture.messages)), (1, 0))
            self.assertEqual(sum(event.cost for event in actions), 1.)
            self.assertEqual([event.kind for event in actions], ["accepted", "unknown"])
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            self.assertEqual(view().allowed_refs, visible)
            evidence.update(original_state=first.state, retired=removed.ref, deletion=deletion.ref, after_operations=sorted(after.operations),
                            action=effect.action_id, origin=origin, observation=observed, readback_value=BODY,
                            receipt=source.ref, closure=result.state, replay_state=replayed.state, replayed=replayed.replayed,
                            retry_reason=repeated.reason, physical_effects=len(fixture.effects), charged=1., cold_replay=True)

        self.drive(run)
        if output := os.environ.get("PISCES_AE_B_LATE_PROOF"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_unrelated_source_withdrawal(self):
        self.exercise("unrelated")

    def test_operation_permission_withdrawal(self):
        self.exercise("operation")

    def test_current_status_withdrawal(self):
        self.exercise("status")
