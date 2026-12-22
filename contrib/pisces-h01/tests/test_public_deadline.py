"""A late public result settles the request without reviving the Bash worker."""

import asyncio
import fcntl
import json
import threading
import time
import unittest
from contextlib import ExitStack, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import test_managed_public as public_fixture
import test_paired_public as paired_fixture
from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from test_public_tools import command

from pisces_h01 import library
from pisces_h01.channel import DEFAULT_TOOL_SECONDS
from pisces_h01.codec import Rejected
from pisces_h01.continuity.actions import (
    Job,
    confirm_timeout,
    timeout_eligible,
    timeout_result,
    verified_timeout,
    web_timeout_eligible,
)
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import confirmed, read
from pisces_h01.continuity.public import ReadLease, read_outcomes, timed_out_pages
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.runtime import session
from sandbox import managed_slots, sealed
from sandbox.continuity_vault import unsettled
from sandbox.period_controller import renew_shelf


class WorkerBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_history_after_public_read_keeps_both_receipt_parents(self):
        async def record(ident, state, *, refs, **details):
            return refs

        broker = SimpleNamespace(
            j=SimpleNamespace(clock=lambda: 1), c=None, record=record,
            g=SimpleNamespace(grant=SimpleNamespace(native_history=True)),
        )
        job = Job(broker, "job", None, None, None)
        job.effects = [
            {"operation": "web", "read": {"ref": ref}} for ref in ("first", "second")
        ]
        job.refs = ["first", "second", *(str(i) for i in range(24))]
        refs = await job.audit("cancelled")
        self.assertEqual(len(refs), len(set(refs)))
        self.assertEqual(set(refs), {"first", "second", *job.refs[-16:]})

    async def test_no_extra_time_for_missing_exit_failed_drains_or_an_unrelated_read(
        self,
    ):
        loop = asyncio.get_running_loop()
        read, running, failed, cancelled, done = [
            loop.create_future() for _ in range(5)
        ]
        failed.set_exception(Rejected("worker_exit"))
        cancelled.cancel()
        done.set_result(None)
        try:
            for worker, expected in (
                (running, read),
                (failed, read),
                (cancelled, read),
                (done, None),
                (done, running),
            ):
                pending = {read, worker} if worker is running else {read}
                with patch(
                    "asyncio.wait", return_value=({worker} - pending, pending)
                ) as wait:
                    with self.assertRaisesRegex(Rejected, "^unconfirmed_worker$"):
                        await confirm_timeout([worker, read], settling_read=expected)
                    wait.assert_awaited_once_with([worker, read], timeout=2)
        finally:
            failed.exception()
            running.cancel()
            read.cancel()

    async def test_stalled_read_exhausts_a_bounded_receipt_grace(self):
        loop = asyncio.get_running_loop()
        read, exited = loop.create_future(), loop.create_future()
        exited.set_result(None)
        try:
            with patch(
                "asyncio.wait", side_effect=[({exited}, {read}), (set(), {read})]
            ) as wait:
                with self.assertRaisesRegex(Rejected, "^unconfirmed_worker$"):
                    await confirm_timeout([exited, read], settling_read=read)
                self.assertEqual(wait.await_count, 2)
                wait.assert_awaited_with({read}, timeout=12)
        finally:
            read.cancel()


@asynccontextmanager
async def workers(native, managed, tool_seconds=DEFAULT_TOOL_SECONDS):
    if not managed:
        yield
        return
    with ExitStack() as stack:
        mounts = sealed.untrusted_mounts(native.home, native.root, personal=True)
        pool = managed_slots.Pool(stack, mounts, 3, tool_seconds=tool_seconds)
        channels = [fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 320) for fd in pool.fds]
        native.managed_slots = managed_slots.Controller(native.home, channels)
        stopped = threading.Event()
        peer = SimpleNamespace(
            poll=lambda: 0 if stopped.is_set() else None, returncode=0
        )
        outer = asyncio.create_task(
            asyncio.to_thread(pool.run, peer, time.monotonic() + 85)
        )
        try:
            yield
        finally:
            stopped.set()
            native.managed_slots.close()
            del native.managed_slots
            if await outer != 0:
                raise RuntimeError("slot supervisor exited unexpectedly")


class PublicDeadline(AsyncCase):
    setUp = public_fixture.Reading.setUp

    def test_receipt_after_worker_timeout_is_not_an_unknown_write(self):
        self.exercise()

    def test_missing_durable_web_receipt_still_blocks(self):
        self.exercise(lost=True)

    def test_managed_slot_exit_and_delayed_public_broker(self):
        self.exercise(managed=True)

    def test_paired_public_lease_binds_both_read_receipts_in_order(self):
        case = paired_fixture.PublicBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.exercise(managed=True, permission=case.grant())

    def test_denial_is_a_known_read_outcome_without_a_body(self):
        self.exercise(denied=True)

    def exercise(self, *, lost=False, managed=False, permission=None, denied=False):
        offset = 0
        lookups = []
        token = "remote_data_is_not_a_command"
        queries = [command("search", query="lunar eclipse dates")]
        if permission:
            queries.append(command("open", url="https://example.org/moon"))
        request = call(
            "sandbox_job",
            "printf early > staged\nprintf partial_worker_data\n"
            + "\n".join(queries)
            + "\ntouch late",
        )
        tail = call("sandbox_job", "touch skipped")
        next_call = call(
            "sandbox_job", "printf once >> continued\nFINAL='Another approach.'"
        )
        wire = HTTP([chat(tools=[request, tail]), chat(tools=[next_call])])

        class Reader:
            limit = permission.web_reads if permission else 2

            def perform(self, obj):
                nonlocal offset
                lookups.append(obj["index"])
                if len(lookups) == len(queries):
                    offset += 16  # Past the 15 second command budget.
                    time.sleep(2.4)  # Deliberately exceed the worker teardown grace.
                if denied:
                    return {"status": "denied", "untrusted": True}
                return {
                    "status": "ok",
                    "untrusted": True,
                    "url": "https://example.org/moon",
                    "title": "Lunar calendar",
                    "text": token,
                    "page": 1,
                    "links": [],
                    "more": False,
                    "truncated": False,
                }

        draft = "A book about two rivers."
        card = {
            "title": "Poems",
            "summary": "A collection.",
            "starts": [{"topic": "River", "page": 1}],
        }
        with session(self.control) as r:
            r.drain()
            library.offer(
                r,
                draft,
                [],
                1,
                book={"sha256": library.index(draft)["sha256"], "card": card},
            )

        async def scenario(j, tid, gate, provider):
            gate.providers["deepseek"] = DeepSeek(provider.profile, wire)
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await asyncio.to_thread(renew_shelf, self.control, Reader.limit)
                # The public lease exercises the paired guards. All transports stay synthetic.
                owner = (
                    SimpleNamespace(grant=permission, j=j, valid=gate.valid)
                    if permission
                    else gate
                )
                lease = ReadLease(owner, Reader(), paired=dm)
                host.broker.public = gate.compiler.horizon.public = lease
                await dm.poll()
                finish = lease.finish

                def record(ref, packet):
                    if lost:
                        raise OSError("no receipt")
                    return finish(ref, packet)

                async with workers(self.native, managed, gate.grant.tool_seconds):
                    with patch.object(lease, "finish", record):
                        stretch = await host.step(tid)
                if wire.failure:
                    raise wire.failure
                self.assertEqual(lookups, list(range(len(queries))))
                state = j.get("action", stretch.jobs[0]).data
                for name in ("staged", "skipped", "late"):
                    self.assertFalse((self.native.work / name).exists())
                self.assertFalse(timeout_eligible(state))
                self.assertFalse(verified_timeout(state, timeout_result()))
                if lost:
                    self.assertEqual(state["state"], "unknown")
                    self.assertFalse(read_outcomes(state, ()))
                    self.assertEqual(gate.controls.reason, "force")
                    self.assertTrue(state["pending"])
                    self.assertNotIn("timeout", state)
                    self.assertEqual(len(wire.calls), 1)
                    return
                self.assertEqual(
                    (state["state"], state["reason"]), ("cancelled", "tool_timeout")
                )
                self.assertFalse(
                    state["pending"]
                    or gate.draining
                    or unsettled(replay(self.control))["action"]
                )
                self.assertEqual((stretch.finish, stretch.errors), ("local_final", []))
                self.assertEqual(len(wire.calls), 2)
                receipt, skipped = [
                    m for m in wire.calls[1]["messages"] if m["role"] == "tool"
                ]
                raw = json.loads(receipt["content"])
                self.assertTrue(verified_timeout(state, raw))
                self.assertEqual(
                    (raw["rc"], raw["stdout"], raw["final"]), (124, "", None)
                )
                self.assertIn("web", raw["stderr"])
                self.assertNotIn(token, receipt["content"])
                self.assertNotIn("partial_worker_data", receipt["content"])
                # The worker result is a timeout. Only the authenticated,
                # structured broker observations accompany the next decision.
                data = read(confirmed(wire.calls[1]["messages"]))
                received = data["public_observations"]
                self.assertEqual(len(received["pages"]), len(queries))
                self.assertTrue(all(p["untrusted"] for p in received["pages"]))
                if denied:
                    self.assertIn("denied", raw["stderr"])
                    self.assertNotIn("reading completed", raw["stderr"])
                    self.assertEqual(
                        received["pages"], [{"status": "denied", "untrusted": True}]
                    )
                else:
                    self.assertEqual(
                        [p["text"] for p in received["pages"]], [token] * len(queries)
                    )
                self.assertNotIn("partial_worker_data", json.dumps(received))
                self.assertEqual(received["worker"], "timed_out")
                self.assertNotIn("partial_worker_data", json.dumps(state))
                later = j.get("unit", stretch.units[-1]).data
                (entry,) = [
                    v
                    for v in later["manifest"]["included"]
                    if v["kind"] == "public_observations"
                ]
                self.assertIn(j.get("action", stretch.jobs[0]).ref, entry["refs"])
                self.assertTrue(
                    all(e["read"]["ref"] in entry["refs"] for e in state["effects"])
                )
                self.assertEqual(timed_out_pages(state, entry["refs"]), received)
                self.assertEqual(
                    list(read_outcomes(state, entry["refs"]).values()),
                    [page["status"] for page in received["pages"]],
                )
                self.assertFalse(read_outcomes(state, []))
                self.assertIsNone(timed_out_pages(state, []))
                self.assertIsNone(
                    timed_out_pages(dict(state, timeout=None), entry["refs"])
                )
                observed = state["web_observations"]
                for bad in (
                    observed + observed,
                    [],
                    [dict(observed[0], remaining=999), *observed[1:]],
                    [
                        dict(observed[0], web=dict(observed[0]["web"], text="fake")),
                        *observed[1:],
                    ],
                    [dict(observed[0], extra="untrusted"), *observed[1:]],
                ):
                    self.assertIsNone(
                        timed_out_pages(
                            dict(state, web_observations=bad), entry["refs"]
                        )
                    )
                    self.assertFalse(
                        read_outcomes(dict(state, web_observations=bad), entry["refs"])
                    )
                if len(observed) == 2:
                    self.assertIsNone(
                        timed_out_pages(
                            dict(state, web_observations=observed[::-1]), entry["refs"]
                        )
                    )
                self.assertEqual(
                    json.loads(skipped["content"]),
                    {"executed": False, "reason": "prior_tool_timeout"},
                )
                self.assertEqual((self.native.work / "continued").read_text(), "once")
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                effects = state["effects"]
                self.assertEqual(len(effects), len(queries))
                effect = effects[-1]
                if len(effects) == 2:
                    self.assertFalse(
                        verified_timeout(dict(state, effects=effects[1:]), raw)
                    )
                    self.assertFalse(
                        verified_timeout(dict(state, effects=effects[::-1]), raw)
                    )
                    for field in ("id", "read"):
                        duplicate = dict(effect, **{field: effects[0][field]})
                        self.assertFalse(
                            web_timeout_eligible(
                                dict(state, effects=[effects[0], duplicate])
                            )
                        )
                self.assertEqual(effect["operation"], "web")
                self.assertTrue(web_timeout_eligible(state))
                for bad in (
                    None,
                    {},
                    [effect, effect],
                    [dict(effect, read={})],
                    [dict(effect, at=state["started"] - 1)],
                    [dict(effect, committed=state["ended"] + 1)],
                    [dict(effect, read=dict(effect["read"], value=None))],
                    [dict(effect, untrusted=True)],
                    [dict(effect, operation="slack")],
                ):
                    self.assertFalse(web_timeout_eligible(dict(state, effects=bad)))
                for diff in (
                    {"operation": "slack"},
                    {"operation": "publish"},
                    {"committed": 0},
                    {"receipt": "0" * 64},
                    {"id": "other"},
                    {"intent": "0" * 64},
                ):
                    self.assertFalse(
                        verified_timeout(
                            dict(state, effects=[dict(effect, **diff)]), raw
                        )
                    )
                self.assertFalse(verified_timeout(dict(state, effects=[]), raw))
                self.assertFalse(verified_timeout(dict(state, pending=effect), raw))
                self.assertFalse(verified_timeout(state, dict(raw, stdout=token)))

        self.drive(
            scenario,
            profile=profile(buffer_seconds=900),
            duration=720000,
            web_reads=2,
            paired_dm=True,
            options={"workspace": True, "local_read_trials": True},
            tool_seconds=15,
            scheduling=Scheduling(image_cognition=True),
            clock={"monotonic": lambda: time.monotonic() + offset},
        )
