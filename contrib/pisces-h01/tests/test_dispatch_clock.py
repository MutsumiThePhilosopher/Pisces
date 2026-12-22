"""The single grant bounds both the pre-dispatch write and actual worker."""

import unittest
from types import SimpleNamespace

from pisces_h01.codec import Rejected, require
from pisces_h01.continuity.actions import Job


class Clock(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 5
        self.end = 100
        self.wait = 0
        self.valid = True
        self.calls = 0

        async def record(ident, state, **attrs):
            self.assertEqual(
                (ident, state, attrs["attempts"]), ("test", "dispatching", 1)
            )
            self.calls += 1
            self.now += self.wait

        def check(unit):
            require(self.valid, "action_stale")

        grant = SimpleNamespace(tool_seconds=15, native_history=False)
        timing = SimpleNamespace(
            monotonic=lambda: self.now, left=lambda: 1000 * max(0, self.end - self.now)
        )
        broker = SimpleNamespace(
            g=SimpleNamespace(grant=grant, controls=timing),
            j=SimpleNamespace(clock=lambda: 1000 * self.now),
            c=None,
            check=check,
            record=record,
        )
        self.job = Job(broker, "test", None, None, None)
        self.job.dispatch_by = self.job.cutoff(self.now)

    async def test_dispatch_time_does_not_reduce_the_worker_interval(self):
        self.wait = 6
        await self.job.dispatch()
        self.assertEqual(self.job.deadline, 26)
        self.now = 25.999
        self.job.check()
        self.now = 26
        with self.assertRaisesRegex(Rejected, "tool_expired"):
            self.job.check()
        with self.assertRaisesRegex(Rejected, "duplicate_worker"):
            await self.job.dispatch()
        self.assertEqual(self.calls, 1)

    async def test_slow_intent_never_starts_or_renews_a_worker(self):
        self.wait = 15
        with self.assertRaisesRegex(Rejected, "tool_expired"):
            await self.job.dispatch()
        self.assertIsNone(self.job.deadline)
        with self.assertRaisesRegex(Rejected, "duplicate_worker"):
            await self.job.dispatch()
        self.assertEqual(self.calls, 1)

    async def test_remaining_grant_bounds_worker_even_when_it_shortens_during_dispatch(
        self,
    ):
        self.wait = 5
        self.end = 12
        await self.job.dispatch()
        self.assertEqual(self.job.deadline, 12)

    async def test_closed_grant_never_arms(self):
        self.wait = 3
        self.end = 8
        with self.assertRaisesRegex(Rejected, "tool_expired"):
            await self.job.dispatch()

    async def test_changed_authority_and_cancellation_stop_the_handoff(self):
        self.valid = False
        with self.assertRaisesRegex(Rejected, "action_stale"):
            await self.job.dispatch()
        self.assertIsNone(self.job.deadline)
        self.assertEqual(self.calls, 1)

    async def test_cancellation_stays_effective(self):
        self.job.cancelled = True
        with self.assertRaisesRegex(Rejected, "tool_expired"):
            await self.job.dispatch()
        self.assertIsNone(self.job.deadline)
