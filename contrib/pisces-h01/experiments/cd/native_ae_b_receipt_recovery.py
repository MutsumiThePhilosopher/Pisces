"""Pinned Care R6 and signed local readbacks under four receipt faults."""
import json
import os
from pathlib import Path

from experiments.care_loop.contracts import ConcernEvent
from experiments.care_loop.goal_settlement import GoalReceipt, elect, project
from experiments.care_loop.intervention import Authority, Fixture, GoalCheck, execute
from experiments.care_loop.native_projection import SOURCE, BoundSample, TypedSample, encode_sample
from experiments.care_loop.test_native_care_effect import NativeCareEffect, SCOPE, SUBJECT
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay, uuid4


GOAL = "prepare_report"
BODY = "Verified draft for the isolated review."


class ReceiptRecovery(NativeCareEffect):
    def exercise(self, variant):
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        file = area / "receipt-proof.json"
        evidence = {"variant": variant, "readbacks": [], "settlements": []}

        async def run(journal, inbox, thread):
            bindings, concern_log, actions, receipts = [], [], [], []
            admitted = set()

            async def bind(key, value, segment, *, refs=(), revision=1, phase="final", coverage="covered"):
                self.clock.advance(1)
                sample = TypedSample(SUBJECT, SCOPE, key, value)
                row = Observation(SOURCE, segment, revision, self.clock(), encode_sample(sample), "synthetic",
                                  phase=phase, coverage=coverage, threads=(thread,), refs=refs)
                await inbox.receive(row)
                binding = BoundSample(journal.get("inbox", row.id, required=True).ref, sample)
                bindings.append(binding)
                return binding

            goal = await bind("goal", GOAL, "goal")
            status = await bind("status", "pending", "status")
            authority = Authority(SCOPE, frozenset({goal.ref, status.ref}), frozenset({"prepare_draft"}),
                                  frozenset({GOAL}), 2.0)
            opp = self.evidence_opportunity(self.read(thread, bindings, authority).snapshot,
                                            ident="c1", goal_key="goal", status_key="status")
            self.assertIsNotNone(opp)
            concern = self.elect(thread, bindings, authority, opp, concern_log)
            candidate = self.action("prepare-local", concern, "prepare_draft", (("key", "report"), ("text", BODY)), 1.0)
            fault = {"untrusted_text": "bad_return", "missing": "verify_unavailable", "wrong": "wrong"}.get(variant)
            fixture = Fixture(SCOPE, {}, {GOAL: GoalCheck("prepare_draft", "report", BODY)},
                              faults={candidate.id: fault} if fault else {})

            def current():
                view = self.read(thread, bindings, Authority(SCOPE, frozenset(b.ref for b in bindings),
                                                             authority.operations, authority.goals, authority.budget))
                return project(concern_log, receipts, scope=SCOPE, now=self.clock(),
                               admitted_receipts=admitted, allowed_refs=view.allowed_refs), view.allowed_refs

            forged = await bind("model-claim", "completed", "text.claim")
            receipts.append(GoalReceipt(forged.ref, self.clock(), SCOPE, SUBJECT, GOAL,
                                        "independent_outcome", "completed", True, (goal.ref,)))
            self.assertEqual(current()[0].statuses[0].state, "unknown")
            initial = execute(candidate, concern, authority, fixture, actions, now=self.clock(), utility_verified=True)
            self.assertEqual(initial.state, {"missing": "unknown", "wrong": "failed"}.get(variant, "succeeded"))
            self.assertEqual(len(fixture.effects), 1)
            effect, = fixture.effects
            origin = self.native.append("observation", source="care-c04-fixture",
                                        content=canonical({"action": effect.action_id, "key": effect.key}))
            if variant != "missing":
                file.write_text(canonical({"draft": fixture.drafts["report"]}) + "\n")

            async def measure(ordinal):
                with self.open() as runtime:
                    observed = runtime.probe("receipt-proof.json", "draft", refs=(origin,))
                    original = runtime.store.adapter.original(runtime.db, observed)
                    row = events.verify(self.control, original)
                    self.assertIn(origin, row["causal_refs"])
                    measurement = row["payload"]
                    self.assertTrue(measurement["covered"])
                    detail = measurement["detail"]
                    found = detail.get("value")
                segment = f"readback.{ordinal}"
                covered = detail.get("exists") and found is not None
                linked = await bind("draft-readback-audit", found, f"audit.{ordinal}", refs=(observed,),
                                    coverage="covered" if covered else "missing")
                # R6 accepts the host's standalone typed samples. Keep the signed
                # observation link in the audit lane and bind its exact ID in the sample.
                proof = canonical(dict(observation=observed, audit=linked.ref, value=found, covered=covered))
                readout = await bind("draft-readback", proof, segment, coverage="covered" if covered else "missing")
                completed = found == BODY
                outcome = "completed" if completed else "unknown"
                receipt_ref = await bind("goal-outcome", canonical(dict(state=outcome, support=readout.ref)),
                                         f"goal.receipt.{ordinal}")
                receipts.append(GoalReceipt(receipt_ref.ref, self.clock(), SCOPE, SUBJECT, GOAL,
                                            "independent_outcome", outcome, completed, (goal.ref, readout.ref)))
                admitted.add(receipt_ref.ref)
                self.assertNotIn(linked.ref, current()[1])
                self.assertEqual(readout.ref in current()[1], bool(covered))
                evidence["readbacks"].append(dict(native=observed, audit=linked.ref, receipt=receipt_ref.ref, support=readout.ref,
                                                 found=found, exists=detail.get("exists"), admitted=completed))
                return readout, segment

            def no_offer(label, expected):
                state, allowed = current()
                self.assertEqual(state.statuses[0].state, expected)
                self.assertFalse(elect(state, allowed_refs=allowed)["broadcasts"])
                evidence["settlements"].append(dict(stage=label, state=expected, eligible=len(state.eligible)))

            first, segment = await measure(1)
            no_offer("first", "unknown" if variant in ("wrong", "missing") else "completed")
            if variant == "withdrawn":
                await bind("draft-readback", first.sample.value, segment, revision=2, phase="deleted", coverage="missing")
                self.assertNotIn(first.ref, current()[1])
                no_offer("withdrawn", "unknown")
            if variant in ("wrong", "missing"):
                # Independent operator fixture provides the correct readback, not a second C04 action.
                file.write_text(canonical({"draft": BODY}) + "\n")
            if variant != "untrusted_text":
                await measure(2)
                no_offer("independently_rechecked", "completed")

            again = execute(candidate, concern, authority, fixture, actions, now=self.clock(), utility_verified=True)
            self.assertTrue(again.replayed)
            self.assertEqual(again.state, initial.state)
            self.assertEqual(len(fixture.effects), 1)
            self.assertEqual(sum(event.kind == "accepted" for event in actions), 1)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(effect_count=len(fixture.effects), first_c04=initial.state, replay_c04=again.state,
                            action=effect.action_id, origin=origin, unadmitted_report=forged.ref, cold_replay=True)

        self.drive(run)
        if path := os.environ.get("PISCES_AE_B_RECOVERY_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_untrusted_tool_text(self):
        self.exercise("untrusted_text")

    def test_missing_readback(self):
        self.exercise("missing")

    def test_incorrect_draft(self):
        self.exercise("wrong")

    def test_withdrawn_prior_readback(self):
        self.exercise("withdrawn")
