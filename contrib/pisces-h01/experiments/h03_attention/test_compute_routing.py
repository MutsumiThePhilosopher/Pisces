"""Beta.3 baseline: observe actual adapter choices under matched synthetic input."""

from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
)


class ComputeRouting(AsyncCase):
    def test_new_threads_follow_remaining_quota_and_existing_thread_stays_pinned(self):
        from pisces_h01.codec import Rejected

        companion_provider = Provider(companion(6, "synthetic"))

        async def run(j, first, gate, primary):
            fresh = Threads(j).open("A second task")
            forced = Threads(j).open("An explicitly routed task")
            body = "Identical synthetic findings for the routing comparison."
            for tid, wanted, actual in (
                (first, None, "codex"),
                (fresh, None, "deepseek"),
                (first, None, "codex"),
                (forced, "deepseek", "deepseek"),
            ):
                result = await gate.submit(invoke(tid, body=body, preferred_backend=wanted))
                self.assertTrue(result.usable, result.receipt.reason)
                self.assertEqual(result.receipt.provider, actual)
                unit = j.get("unit", result.id, required=True).data
                self.assertEqual(unit["thread"], tid)
                self.assertIsNotNone(unit["presented"])
            with self.assertRaisesRegex(Rejected, "compute_route_owner"):
                await gate.submit(invoke(first, body=body, preferred_backend="deepseek"))
            self.assertEqual((len(primary.calls), len(companion_provider.calls)), (2, 2))
            self.assertEqual(gate.ledger.remaining(), 2)
            self.assertFalse(gate.ledger.pending())
        self.drive(run, paired_dm=True, policy_version=MIXED, calls=6,
                   scheduling=Scheduling(image_cognition=True),
                   options={"workspace": True}, extra=(companion_provider,))


class ComputeAdmission(AsyncCase):
    def test_admission_rejects_missing_capability_evidence_stale_read_and_empty_budget(self):
        from dataclasses import replace
        from unittest.mock import patch

        from pisces_h01.codec import Rejected
        from pisces_h01.continuity import cognition_compute as compute

        from test_native_sources import message

        real_admit = compute.admit
        dependency = "status.calibration"

        async def run(j, thread, gate, adapter):
            issued = []
            initial = await gate.inbox.receive(message(thread, 1, "Initial calibration",
                                                       affects=(dependency,)))
            seen_ref = j.get("inbox", initial, required=True).ref

            def observe(g, inv, packet, need):
                good = real_admit(g, inv, packet, need)
                if issued:
                    return good
                readset = packet.envelope["readset"]
                self.assertIn(dependency, readset)
                source_need = compute.ComputeNeed(evidence=(seen_ref,),
                                                  versions=((dependency, readset[dependency]),))
                supported = real_admit(g, inv, packet, source_need)
                self.assertEqual(supported.provider, "codex")
                for missing, error in (
                    (replace(source_need, required=("typed_tools",)), "compute_capability"),
                    (replace(source_need, evidence=("not-presented",)), "compute_evidence_missing"),
                ):
                    with self.assertRaisesRegex(Rejected, error):
                        real_admit(g, inv, packet, missing)
                issued.append((inv, packet, source_need))
                return good

            with patch.object(compute, "admit", side_effect=observe):
                first = await gate.submit(invoke(thread, depends=(dependency,)))
            self.assertTrue(first.usable, first.receipt.reason)
            old, packet, source_need = issued[0]
            await gate.inbox.receive(message(thread, 2, "Calibration revised",
                                             affects=(dependency,)))
            with self.assertRaisesRegex(Rejected, "compute_evidence_stale"):
                real_admit(gate, old, packet, source_need)
            self.assertEqual(len(adapter.calls), 1)
            self.assertEqual(gate.ledger.remaining(), 1)
            second = await gate.submit(invoke(thread))
            self.assertTrue(second.usable, second.receipt.reason)
            with self.assertRaisesRegex(Rejected, "compute_budget"):
                real_admit(gate, old, packet)
            self.assertEqual(len(adapter.calls), 2)
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(gate.ledger.remaining(), 0)

        self.drive(run, calls=2, scheduling=Scheduling(image_cognition=True),
                   options={"workspace": True})
