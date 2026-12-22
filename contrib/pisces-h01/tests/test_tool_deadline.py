"""Native Flash deadline feedback with a real worker, journal and fake transport."""

import asyncio
import json
import secrets
import time
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from test_managed_native import bash

from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.actions import Job, confirm_timeout, verified_timeout
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek, verified_results


class Deadline(AsyncCase):
    def test_expiry_while_recording_dispatch_does_not_start_the_worker(self):
        offset = 0
        job = call("sandbox_job", "touch never_started")
        tail = call("sandbox_job", "touch skipped")
        audit = Job.audit

        async def delayed(worker, state="running", **details):
            nonlocal offset
            ref = await audit(worker, state, **details)
            if state == "dispatching" and not offset:
                offset += 16
            return ref

        async def scenario(j, t, g, p):
            wire = HTTP([chat(tools=[job, tail]), chat(bash("FINAL='Done.'"))])
            g.providers["deepseek"] = DeepSeek(p.profile, wire)
            async with Host(g, self.native) as host:
                with patch.object(Job, "audit", delayed):
                    stretch = await host.step(t)
                if wire.failure:
                    raise wire.failure
                first = j.get("action", stretch.jobs[0]).data
                self.assertEqual(first["reason"], "tool_expired")
                self.assertNotIn("started", first)
                self.assertFalse(first.get("effects") or first.get("pending"))
                self.assertEqual((stretch.finish, stretch.errors), ("local_final", []))
                self.assertEqual(len(wire.calls), 2)
                result, skipped = [
                    json.loads(m["content"])
                    for m in wire.calls[-1]["messages"]
                    if m["role"] == "tool"
                ]
                self.assertEqual((result["rc"], result["stdout"]), (124, ""))
                self.assertIn("never started", result["stderr"])
                self.assertTrue(verified_timeout(first, result))
                for change in (
                    {"started": first["ended"]},
                    {"reason": "tool_timeout"},
                    {"effects": [{"operation": "slack"}]},
                    {"pending": {"operation": "web"}},
                    {"refusals": ["tool_expired"]},
                    {"attempts": 2},
                    {"checked": first["checked"] + 1},
                    {"lease": uuid4()},
                    {"timeout": None},
                ):
                    self.assertFalse(verified_timeout(dict(first, **change), result))
                self.assertEqual(
                    skipped, {"executed": False, "reason": "prior_tool_timeout"}
                )
                self.assertFalse(any((self.native.work / f).exists()
                                     for f in ("never_started", "skipped")))
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(
            scenario, profile=profile(buffer_seconds=900), tool_seconds=15,
            duration=720000, clock={"monotonic": lambda: time.monotonic() + offset},
        )

    def test_expired_on_first_socket_request_is_still_one_closed_timeout(self):
        offset = 0
        job = call("sandbox_job", "touch staged\ncontinuity conversation")
        tail = call("sandbox_job", "touch skipped")
        submit = Job.submit

        async def late(worker, raw):
            nonlocal offset
            offset += 16  # Time elapsed before the first local channel request.
            return await submit(worker, raw)

        async def scenario(j, t, g, p):
            link = HTTP(
                [chat(tools=[job, tail]), chat(bash("FINAL='Stopped waiting.'"))]
            )
            g.providers["deepseek"] = DeepSeek(p.profile, link)
            async with Host(g, self.native) as host:
                with patch.object(Job, "submit", late):
                    stretch = await host.step(t)
                if link.failure:
                    raise link.failure
                first = j.get("action", stretch.jobs[0]).data
                self.assertEqual(first["reason"], "tool_timeout")
                self.assertEqual(first["refusals"], ["tool_expired"])
                self.assertFalse(first.get("effects") or first.get("pending"))
                self.assertEqual((stretch.finish, stretch.errors), ("local_final", []))
                self.assertEqual(len(link.calls), 2)
                result, skipped = [
                    json.loads(m["content"])
                    for m in link.calls[-1]["messages"]
                    if m["role"] == "tool"
                ]
                self.assertEqual((result["rc"], result["stdout"]), (124, ""))
                self.assertTrue(verified_timeout(first, result))
                for flags in (
                    [],
                    ["denied"],
                    ["tool_expired"] * 2,
                    ["other", "tool_expired"],
                ):
                    self.assertFalse(
                        verified_timeout(dict(first, refusals=flags), result)
                    )
                self.assertEqual(
                    skipped, {"executed": False, "reason": "prior_tool_timeout"}
                )
                self.assertFalse(
                    any((self.native.work / f).exists() for f in ("staged", "skipped"))
                )
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(
            scenario,
            profile=profile(buffer_seconds=900),
            tool_seconds=15,
            duration=720000,
            clock={"monotonic": lambda: time.monotonic() + offset},
        )

    def test_timeout_is_an_observation_without_replay_or_staged_output(self):
        marker = "private-" + secrets.token_hex(8)
        bad = call("sandbox_job", "printf " + marker + "; printf staged > unpublished\nsleep 12")
        next_job = call("sandbox_job", "printf once >> continued")
        received = []

        def respond(packets):
            if len(packets) == 1:
                return chat(tools=[bad])
            tools = [m for m in packets[-1]["messages"] if m["role"] == "tool"]
            if len(packets) == 2:
                (receipt,) = tools
                self.assertEqual(receipt["tool_call_id"], bad["id"])
                raw = json.loads(receipt["content"])
                self.assertEqual((raw["rc"], raw["stdout"], raw["final"]), (124, "", None))
                self.assertIn("tool_timeout", raw["stderr"])
                self.assertNotIn(marker, receipt["content"])
                self.assertFalse((self.native.work / "unpublished").exists())
                received.append(raw)
                return chat(tools=[next_job])
            self.assertEqual(len(packets), 3)
            self.assertEqual([x["tool_call_id"] for x in tools], [bad["id"], next_job["id"]])
            self.assertEqual(json.loads(tools[-1]["content"])["rc"], 0)
            return chat(bash("FINAL='Using the second approach.'"))

        async def scenario(j, t, g, p):
            link = HTTP(respond)
            g.providers["deepseek"] = DeepSeek(p.profile, link)
            async with Host(g, self.native) as h:
                stretch = await h.step(t)
                if link.failure:
                    raise link.failure
                self.assertEqual(
                    (stretch.code, stretch.finish, stretch.errors), (0, "local_final", [])
                )
                self.assertEqual(len(link.calls), 3)
                self.assertEqual((self.native.work / "continued").read_text(), "once")
                self.assertFalse((self.native.work / "unpublished").exists())
                self.assertFalse(h.broker.running or g.ledger.pending() or g.draining)
                actions = [j.get("action", ident).data for ident in stretch.jobs]
                timed, other = actions[:2]
                self.assertEqual(
                    [a["call"] for a in actions if a["call"]], [bad["id"], next_job["id"]]
                )
                self.assertEqual(
                    (timed["state"], timed["reason"], timed["attempts"]),
                    ("cancelled", "tool_timeout", 1),
                )
                self.assertIsNone(timed["rc"])
                self.assertIsNone(timed["result"])
                self.assertFalse(timed["pending"] or timed["effects"])
                self.assertEqual(other["state"], "finished")
                (raw,) = received
                self.assertTrue(verified_timeout(timed, raw))
                self.assertEqual(timed["timeout"]["hash"], hashed(raw))
                for name in ("code", "started", "pending", "rc", "result", "effects", "refusals"):
                    reduced = dict(timed)
                    del reduced[name]
                    self.assertFalse(verified_timeout(reduced, raw))
                for changed in (
                    dict(id=uuid4()),
                    dict(request=uuid4()),
                    dict(grant=uuid4()),
                    dict(epoch=timed["epoch"] + 1),
                    dict(thread=uuid4()),
                    dict(run=uuid4()),
                    dict(call=next_job["id"]),
                    dict(started=None),
                    dict(ended=None),
                    dict(code=hashed("wrong")),
                    dict(state="unknown"),
                    dict(rc=124),
                    dict(reason="job_cancelled"),
                    dict(capability="memory_read"),
                    dict(effects=other["effects"]),
                    dict(pending={"effect": 1}),
                    dict(refusals=["denied"]),
                    {"refusals": ["tool_expired"]},
                    dict(attempts=2),
                    dict(attempts=True),
                    dict(partial=True),
                    dict(published=["item"]),
                    dict(timeout=None),
                    dict(result=hashed(raw)),
                ):
                    with self.subTest(changed=list(changed)):
                        self.assertFalse(verified_timeout(dict(timed, **changed), raw))
                unit = j.get("unit", timed["request"]).data
                for change in (
                    dict(rc=0),
                    dict(stdout=marker),
                    dict(stderr="short"),
                    dict(final="done"),
                ):
                    with self.assertRaisesRegex(Rejected, "unverified_tool"):
                        verified_results(
                            g, unit, p.profile, ["synthetic"], [(timed["id"], dict(raw, **change))]
                        )
                self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(scenario, profile=profile(), tool_seconds=3)

    def test_command_exit_124_is_not_a_controller_timeout(self):
        job = call("sandbox_job", "printf tool_timeout >&2; exit 124")

        async def scenario(j, t, g, p):
            wire = HTTP([chat(tools=[job]), chat(bash("FINAL='Noted the command error.'"))])
            g.providers["deepseek"] = DeepSeek(p.profile, wire)
            async with Host(g, self.native) as host:
                result = await host.step(t)
                first = j.get("action", result.jobs[0]).data
                self.assertEqual((result.code, result.errors), (0, []))
                self.assertEqual(
                    (first["state"], first["reason"], first["rc"]), ("failed", "command_error", 124)
                )
                self.assertNotIn("timeout", first)
                raw = json.loads(wire.calls[1]["messages"][-2]["content"])
                self.assertEqual(raw["stderr"], "tool_timeout")
                self.assertFalse(verified_timeout(first, raw))

        self.drive(scenario, profile=profile())

    def test_timeout_label_without_a_confirmed_exit_is_not_feedback(self):
        self.unproven("tool_timeout")

    def test_expiry_label_alone_never_confirms_non_dispatch(self):
        self.unproven("tool_expired")

    def unproven(self, reason):
        async def scenario(j, t, g, p):
            wire = HTTP([chat(tools=[call("sandbox_job", "true")])])
            g.providers["deepseek"] = DeepSeek(p.profile, wire)

            async def incomplete(worker, *args):
                await worker.audit("dispatching", attempts=1)
                if reason == "tool_timeout":
                    await worker.audit(started=j.clock())
                raise Rejected(reason)

            async with Host(g, self.native) as host:
                with patch.object(Job, "launch", incomplete):
                    result = await host.step(t)
                first = j.get("action", result.jobs[0]).data
                self.assertEqual(result.errors, ["unverified_tool"])
                self.assertEqual((len(wire.calls), first["reason"]), (1, reason))
                self.assertNotIn("timeout", first)

        self.drive(scenario, profile=profile())

    def test_committed_append_cannot_claim_clean_timeout_or_run_the_suffix(self):
        code = (
            "traj append --field type=observation --field source=monolith "
            "--field content=deadline_observation\nsleep 12"
        )
        first = call("sandbox_job", code)
        other = call("sandbox_job", "touch not_expected")

        async def scenario(j, t, g, p):
            wire = HTTP([chat(tools=[first, other])])
            g.providers["deepseek"] = DeepSeek(p.profile, wire)
            async with Host(g, self.native) as host:
                result = await host.step(t)
                self.assertEqual((result.code, result.errors), (1, ["unverified_tool"]))
                (ident,) = result.jobs
                timed = j.get("action", ident).data
                self.assertEqual((timed["state"], timed["reason"]), ("cancelled", "tool_timeout"))
                self.assertNotIn("timeout", timed)
                self.assertFalse(timed["pending"] or g.ledger.pending() or host.broker.running)
                (effect,) = timed["effects"]
                self.assertEqual(effect["operation"], "append")
                self.assertTrue(effect["receipt"] and effect["committed"])
                self.assertEqual(len(wire.calls), 1)
                self.assertFalse((self.native.work / "not_expected").exists())
                self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(scenario, profile=profile(), tool_seconds=4)

    def test_unconfirmed_worker_remains_unknown_and_stops(self):
        async def scenario(j, t, g, p):
            wire = HTTP([chat(tools=[call("sandbox_job", "true")])])
            g.providers["deepseek"] = DeepSeek(p.profile, wire)

            async def interrupted(worker, *args):
                await worker.audit("dispatching", attempts=1)
                await worker.audit(started=j.clock())
                raise Rejected("unconfirmed_worker")

            async with Host(g, self.native) as host:
                with patch.object(Job, "launch", interrupted):
                    await host.step(t)
                (row,) = j.items("action").values()
                self.assertEqual(
                    (row.data["state"], row.data["reason"]), ("unknown", "unconfirmed_worker")
                )
                self.assertNotIn("timeout", row.data)
                self.assertEqual(len(wire.calls), 1)
                self.assertEqual(g.controls.reason, "force")
                self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(scenario, profile=profile())


class Teardown(unittest.IsolatedAsyncioTestCase):
    async def test_missing_worker_close_never_mints_a_receipt(self):
        worker = asyncio.create_task(asyncio.sleep(30))
        try:
            with self.assertRaisesRegex(Rejected, "^unconfirmed_worker$"):
                await confirm_timeout([worker])
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def test_worker_error_and_cancelled_drains_are_not_receipts(self):
        async def refused():
            raise Rejected("worker_exit")

        failed = asyncio.create_task(refused())
        cancelled = asyncio.create_task(asyncio.sleep(30))
        cancelled.cancel()
        for task in (failed, cancelled):
            with self.assertRaisesRegex(Rejected, "^unconfirmed_worker$"):
                await confirm_timeout([task])
