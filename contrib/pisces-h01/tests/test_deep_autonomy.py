"""Native smoke for the new window and capacity checks without a provider call."""
import asyncio
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from deep_fixture import HTTP, chat
from pisces_h01.codec import Rejected, millis
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.providers.deepseek import DeepSeek
from sandbox import deep_autonomy
from sandbox.deep_autonomy import (Authority, GRANT_MARGIN, MAX_LEASE, NATIVE_CAPACITY,
                                   PEAK_CAP, SMOKE, WINDOW, policy, run_owner)
from support import Case
from test_managed_native import bash


class Window(Case):
    def test_native_owner_closes_for_money_with_unused_slots(self):
        probe = policy(uuid4(), millis() + 90_000, None, PEAK_CAP, live=False)
        route = probe.backends["deepseek"]
        hold = route.price(route.max_input, route.max_output)
        grant = policy(uuid4(), millis() + 90_000, None, hold, live=False)
        transport = HTTP(lambda _: chat(bash("FINAL='one affordable synthetic result'")))
        provider = DeepSeek(grant.backends["deepseek"], transport)
        trace = []
        result = asyncio.run(run_owner(self.native, self.control, grant, provider, None,
                                       trace.append, lambda: None))
        self.assertEqual((result["phase"], len(transport.calls)), ("money_limit", 1))
        close, = [row for row in trace if row["kind"] == "runtime.closed"]
        self.assertEqual(close["details"]["reason"], "money_limit")
        self.assertEqual(trace[-1]["kind"], "runtime.stopped")
        self.assertEqual(trace[-1]["details"]["remaining"], NATIVE_CAPACITY - 1)

    def test_without_requested_duration_the_authorized_lease_can_expire(self):
        grant = policy(uuid4(), millis() + 20_000, None, 1_000_000, live=False)
        transport = HTTP(lambda _: chat(bash("FINAL='completed local fixture'")))
        provider = DeepSeek(grant.backends["deepseek"], transport)
        trace = []
        result = asyncio.run(run_owner(self.native, self.control, grant, provider, None,
                                       trace.append, lambda: None))
        self.assertEqual(result["phase"], "expired", result)
        self.assertGreaterEqual(result["model_input_presentations"], 1)
        self.assertEqual(trace[-1]["kind"], "runtime.stopped")
        self.assertEqual(trace[-1]["details"]["pending"], [])

    def test_unassigned_autonomy_executes_and_reaches_signed_timeout(self):
        grant = policy(uuid4(), millis() + 60_000, SMOKE, 1_000_000, live=False)
        reply = bash("printf '%s' autonomous > autonomous.marker\nFINAL='local fixture'")
        transport = HTTP(lambda _: chat(reply))
        provider = DeepSeek(grant.backends["deepseek"], transport)
        trace = []
        ready = []
        result = asyncio.run(run_owner(self.native, self.control, grant, provider, SMOKE,
                                       trace.append, lambda: ready.append(time.monotonic())))
        self.assertEqual(len(ready), 1)
        self.assertGreaterEqual(result["owner_elapsed_ms"], SMOKE * 1000, result)
        self.assertEqual(result["phase"], "pause")
        self.assertGreaterEqual(result["activity_starts"], 1)
        self.assertEqual(result["model_input_presentations"], len(transport.calls))
        self.assertEqual(result["signed_window"], "PARTIAL")
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["external_model_identity"], "NOT_VERIFIED")
        self.assertGreaterEqual(len(transport.calls), 1)
        self.assertEqual((self.native.work / "autonomous.marker").read_text(), "autonomous")
        self.assertEqual(trace[-1]["kind"], "runtime.stopped")
        self.assertEqual(trace[-1]["details"]["pending"], [])


class WireContract(TestCase):
    def test_session_requires_matching_projection_before_claiming_window(self):
        class ReportFixture(Authority):
            async def run(self):
                self.rows.append(dict(unit=uuid4(), status="terminal", http=200, completion="fixture",
                                      hold=163_840, usage=dict(in_tok=142, out_tok=83, cached=30, uncached=112)))
                self.credit = 163_840
                return dict(phase="pause", failures=[], model_input_presentations=1, owner_elapsed_ms=SMOKE * 1000)

        with TemporaryDirectory() as folder, patch.object(deep_autonomy, "Authority", ReportFixture):
            root = Path(folder)
            self.assertEqual(asyncio.run(deep_autonomy.session(root, uuid4(), SMOKE, PEAK_CAP, live=False)), 4)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["status"], "PARTIAL")
            self.assertEqual(report["request_reservations"], 1)
            self.assertEqual(report["receipts"]["status"], "UNAVAILABLE")

    def test_no_requested_duration_uses_existing_finite_lease(self):
        with TemporaryDirectory() as folder:
            entry = Authority(Path(folder), uuid4(), None, PEAK_CAP, live=False)
            self.assertIsNone(entry.seconds)
            self.assertEqual(entry.span, MAX_LEASE)
            self.assertEqual(entry.grant.duration_ms, (MAX_LEASE - GRANT_MARGIN) * 1000)
            self.assertTrue(entry.grant.scheduling.listen_when_idle)
            self.assertTrue(entry.grant.scheduling.exploration)

    def test_live_shape_is_exactly_two_hours_at_existing_per_request_limits(self):
        grant = policy(uuid4(), millis() + 7_300_000, WINDOW, PEAK_CAP, live=False)
        route = grant.backends["deepseek"]
        self.assertEqual(grant.duration_ms, 7_230_000)
        self.assertEqual(grant.rest_ms, 0)
        self.assertEqual(route.minimum_interval_ms, 0)
        self.assertEqual(route.limit, NATIVE_CAPACITY)
        self.assertLessEqual(route.limit * route.price(route.max_input, route.max_output), PEAK_CAP)
        with self.assertRaisesRegex(Rejected, "autonomy_duration"):
            policy(uuid4(), millis() + 30_000, SMOKE, 1_000_000, live=True)
        with self.assertRaisesRegex(Rejected, "autonomy_budget"):
            policy(uuid4(), millis() + 7_300_000, WINDOW, 1, live=False)

    def test_outer_refuses_before_ready_and_at_money_limit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            entry = Authority(root, uuid4(), WINDOW, PEAK_CAP, live=False)
            with self.assertRaisesRegex(Rejected, "autonomy_permits"):
                entry.validate({}, b"")
            self.assertEqual(list(root.iterdir()), [])
            entry.ready = True
            entry.credit = entry.cap
            with self.assertRaisesRegex(Rejected, "autonomy_money_limit"):
                entry.validate({}, b"")
            self.assertEqual(list(root.iterdir()), [])

    def test_trace_can_arrive_between_protocol_frames(self):
        async def run(root):
            from pisces_h01.continuity.providers import secure_http as wire

            entry = Authority(root, uuid4(), WINDOW, PEAK_CAP, live=False)
            entry.ready = True
            stream = asyncio.StreamReader()
            row = {"grant": entry.grant.id, "kind": "runtime.opened"}
            stream.feed_data(wire.encode(b"T", row) + wire.encode(b"S", b"fixture"))
            stream.feed_eof()
            self.assertEqual(await entry.receive(stream), (b"S", b"fixture"))
            self.assertEqual(json.loads(entry.trace.read_text()), row)

        with TemporaryDirectory() as folder:
            asyncio.run(run(Path(folder)))
