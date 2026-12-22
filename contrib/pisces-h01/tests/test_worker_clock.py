"""Bound the private channel to the operator's worker ceiling, including non-default grants."""
import asyncio
import json
import os
import socket
import time
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase
import test_managed_public as public_fixture
from pisces_h01 import channel, public_read
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_slots


class WorkerClock(unittest.TestCase):
    def test_public_read_and_append_share_the_worker_clock(self):
        class Probe(socket.socket):
            def settimeout(self, seconds):
                seen.append(seconds)
                super().settimeout(seconds)

        for budget in (1, 4, 15, 20, 90, None):
            seen = []
            host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            with self.subTest(budget=budget), host, child:
                env = {"HEADLONG_H01_APPEND_FD": str(child.fileno())}
                if budget is not None:
                    env["HEADLONG_H01_TOOL_SECONDS"] = str(budget)
                receipt = uuid4()
                with patch.dict(os.environ, env, clear=True), patch.object(socket, "socket", Probe):
                    host.sendall(canonical(dict(web=public_read.failure("offline"), id=receipt,
                                                remaining=0, block_remaining=0)).encode())
                    answer = channel.read_public(public_read.request("search", {"query": "rain"}))
                    self.assertEqual(answer["status"], "offline")
                    host.sendall(canonical({"id": receipt}).encode())
                    self.assertEqual(channel.submit({"test": "append"}), receipt)
                    self.assertEqual(seen, [budget, budget] if budget else [15, 10])

    def test_missing_legacy_limit_and_invalid_worker_settings(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(channel.worker_seconds(), 15)
            self.assertEqual(channel.worker_seconds(10), 10)
            for raw in ("", "0", "00", "01", "-1", "3.5", "+7", "１２", " 4", "91", "100000"):
                with self.subTest(raw=raw):
                    os.environ[channel.TOOL_SECONDS] = raw
                    with self.assertRaises(Rejected):
                        channel.worker_seconds()

    def test_pool_refuses_an_invalid_duration_before_opening_a_slot(self):
        for value in (0, 91, True, 2.5, "15", None):
            with self.subTest(value=value), self.assertRaises(Rejected):
                managed_slots.Pool(None, None, 1, tool_seconds=value)


class LongClock(AsyncCase):
    setUp = public_fixture.Reading.setUp

    def test_receipt_past_legacy_client_worker_and_namespace_cutoffs(self):
        # The real slot has separate processes and clocks. A mocked controller
        # clock cannot detect the worker killing its child at 15s or 24s.
        from deep_fixture import HTTP, call, chat, profile
        from pisces_h01 import library
        from pisces_h01.continuity.direct import Paired
        from pisces_h01.continuity.journal import replay
        from pisces_h01.continuity.native import Host
        from pisces_h01.continuity.providers.deepseek import DeepSeek
        from pisces_h01.continuity.public import ReadLease
        from pisces_h01.continuity.scheduler import Scheduling
        from pisces_h01.runtime import session
        from sandbox.period_controller import renew_shelf
        from test_public_deadline import workers
        from test_public_tools import command

        seen = []

        class Reader:
            limit = 2

            def perform(self, obj):
                seen.append(obj["index"])
                time.sleep(25)
                return dict(status="ok", untrusted=True, url="https://example.org/moon",
                            title="Lunar calendar", text="late_fixture_result", page=1,
                            links=[], more=False, truncated=False)

        with session(self.control) as r:
            r.drain()
            library.offer(r, "An offline study of orbits.", [], 1)
        query = command("search", query="lunar eclipse dates")
        first = call("sandbox_job", 'test "$HEADLONG_H01_TOOL_SECONDS" = 35\n' + query)
        end = call("sandbox_job", "FINAL='Read once.'")
        wire = HTTP([chat(tools=[first]), chat(tools=[end])])

        async def run(journal, thread, gate, provider):
            gate.providers["deepseek"] = DeepSeek(provider.profile, wire)
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await asyncio.to_thread(renew_shelf, self.control, Reader.limit)
                host.broker.public = gate.compiler.horizon.public = ReadLease(gate, Reader(), paired=dm)
                await dm.poll()
                async with workers(self.native, True, gate.grant.tool_seconds):
                    turn = await host.step(thread)
                if wire.failure:
                    raise wire.failure
                self.assertEqual(seen, [0])
                self.assertEqual((turn.finish, turn.errors), ("local_final", []))
                self.assertEqual(len(wire.calls), 2)
                receipt, = [m for m in wire.calls[1]["messages"] if m["role"] == "tool"]
                result = json.loads(receipt["content"])
                self.assertEqual(result["rc"], 0)
                self.assertIn("late_fixture_result", result["stdout"])
                job = journal.get("action", turn.jobs[0]).data
                self.assertEqual(job["state"], "finished")
                self.assertFalse(job.get("pending"))
                self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(run, profile=profile(buffer_seconds=900), duration=720000, web_reads=2,
                   paired_dm=True, options=dict(workspace=True, local_read_trials=True), tool_seconds=35,
                   scheduling=Scheduling(image_cognition=True))
