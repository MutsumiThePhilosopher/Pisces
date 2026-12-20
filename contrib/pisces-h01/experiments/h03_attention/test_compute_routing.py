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
            self.assertEqual((len(primary.calls), len(companion_provider.calls)), (2, 2))
            self.assertEqual(gate.ledger.remaining(), 2)
            self.assertFalse(gate.ledger.pending())
        self.drive(run, paired_dm=True, policy_version=MIXED, calls=6,
                   scheduling=Scheduling(image_cognition=True),
                   options={"workspace": True}, extra=(companion_provider,))
