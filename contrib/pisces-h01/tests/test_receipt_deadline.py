"""A delayed Slack receipt settles exactly once, even across the worker deadline."""

import json
import time
from unittest.mock import patch

import test_managed_direct as direct
from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from test_managed_native import bash

from pisces_h01.codec import hashed
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.outbound import Outbound
from pisces_h01.continuity.providers.deepseek import DeepSeek
from sandbox import slack_native


class ReceiptDeadline(AsyncCase):
    setUp = direct.Direct.setUp
    count = direct.Direct.count
    post = direct.Direct.post

    def test_completed_late_receipt_is_returned_once(self):
        self.exercise()

    def test_late_first_part_does_not_authorize_another_part(self):
        self.exercise(multiple=True)

    def test_late_unconfirmed_part_still_closes_without_feedback(self):
        self.exercise(lost=True)

    def test_stop_after_delivery_still_fences_feedback(self):
        self.exercise(stop=True)

    def test_slow_native_preparation_after_admission_only_releases_one_part(self):
        self.exercise(multiple=True, slow_prepare=True)

    def test_journal_before_worker_does_not_spend_its_delivery_time(self):
        self.exercise(slow_dispatch=True)

    def test_expired_before_admission_never_gets_ticket_or_cooldown(self):
        self.abort("tool_expired")

    def test_cancelled_during_native_preparation_never_spends_cooldown(self):
        self.abort("job_cancelled")

    def test_cooldown_is_reported_to_model_before_posting(self):
        self.abort("cooldown")

    def abort(self, reason):
        request = call("sandbox_job", literal("share", "The bridge is open."))
        offset = 0

        async def scenario(j, tid, gate, provider):
            wire = HTTP([chat(tools=[request]), chat(bash("FINAL='No delivery.'"))])
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("Is the bridge open?")
                await dm.poll()

                async def first(packet, activity, req):
                    return "NO_REPLY" if packet.envelope["role"] == "responder" else "Bridge."

                provider.respond = first
                self.assertEqual((await dm.respond()).errors, [])
                self.time += 5
                before = self.count()
                gate.providers["deepseek"] = DeepSeek(provider.profile, wire)
                mark = self.store.root / "initiative"
                if reason == "cooldown":
                    from sandbox.slack_pair import atomic
                    atomic(mark, json.dumps({"at": self.time - 10}).encode())
                original_emit, original_root = j.emit, slack_native.at_root

                def emit(kind, *args, **kwargs):
                    nonlocal offset
                    event = original_emit(kind, *args, **kwargs)
                    if reason == "tool_expired" and kind == "part.reserved":
                        offset += gate.grant.tool_seconds + 1
                    return event

                def prepare(runtime, ticket):
                    anchor = original_root(runtime, ticket)
                    if reason == "job_cancelled":
                        (job,) = host.broker.running.values()
                        job.cancelled = True
                    return anchor

                with patch.object(j, "emit", emit), patch.object(slack_native, "at_root", prepare):
                    await host.step(tid)
                if wire.failure:
                    raise wire.failure
                self.assertEqual(self.count(), before)
                (part,) = [row.data for row in j.items("part").values()]
                self.assertEqual((part["state"], part["reason"]), ("skipped", reason))
                self.assertNotIn("out", part)
                self.assertFalse(dm.outbound.blocked)
                self.assertEqual(mark.exists(), reason == "cooldown")
                if mark.exists():
                    self.assertEqual(self.store.read(mark)["at"], self.time - 10)
                if reason == "job_cancelled":
                    self.assertEqual(len(wire.calls), 1)
                else:
                    (reply,) = [m for m in wire.calls[1]["messages"] if m["role"] == "tool"]
                    result = json.loads(json.loads(reply["content"])["stdout"])
                    self.assertEqual(result["reason"], reason)
                    self.assertEqual(result["parts"], ["skipped"])
                self.assertFalse(any(op == "chat.postMessage" for op, _ in self.web.calls))
                self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(
            scenario,
            profile=profile(buffer_seconds=900),
            duration=720000,
            paired_dm=True,
            initiative_limit=1,
            tool_seconds=15,
            options={"workspace": True},
            clock={"monotonic": lambda: time.monotonic() + offset},
        )

    def exercise(
        self,
        *,
        multiple=False,
        lost=False,
        stop=False,
        slow_prepare=False,
        slow_dispatch=False,
    ):
        message = "I found the map."
        if multiple:
            message += "\n[[next]]\nThis part must not be sent."
        request = call("sandbox_job", literal("share", message))
        offset = 0
        original = Outbound._post
        at_root = slack_native.at_root

        async def scenario(j, tid, gate, provider):
            nonlocal offset
            wire = HTTP(
                [chat(tools=[request]), chat(bash("FINAL='Recorded the outcome.'"))]
            )
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("Let me know about the map.")
                await dm.poll()

                async def first(packet, activity, request):
                    return (
                        "NO_REPLY"
                        if packet.envelope["role"] == "responder"
                        else "The map."
                    )

                provider.respond = first
                initial = await dm.respond()
                self.assertEqual(initial.errors, [])
                self.time += 5
                before = self.count()
                prior = len(self.native.rows("delivery"))
                gate.providers["deepseek"] = DeepSeek(provider.profile, wire)

                def prepare(runtime, ticket):
                    nonlocal offset
                    result = at_root(runtime, ticket)
                    if slow_prepare:
                        # The worker has exited on time and the controller already
                        # has the first ticket. Only native projection is slow.
                        offset += gate.grant.tool_seconds + 4
                    return result

                def delayed(owner, intent, text, check, proof):
                    nonlocal offset
                    outcome = original(owner, intent, text, check, proof)
                    self.assertEqual(outcome, "simulated")
                    if not slow_prepare:
                        offset += gate.grant.tool_seconds + 4
                    if stop:
                        (job,) = host.broker.running.values()
                        job.cancelled = True
                    if lost:
                        raise TimeoutError("acknowledgement lost")
                    return outcome

                saved = j.emit
                phases = []

                def slow_receipt(kind, *args, **kwargs):
                    nonlocal offset
                    result = saved(kind, *args, **kwargs)
                    if slow_dispatch and kind == "action.dispatching":
                        phases.append(kind)
                        offset += 5.4  # No process has been handed this command yet.
                    if slow_dispatch and kind == "part.reserved":
                        phases.append(kind)
                        offset += 10.9  # The worker and first reservation fit in 15 s.
                    return result

                with (
                    patch.object(Outbound, "_post", delayed),
                    patch.object(slack_native, "at_root", prepare),
                    patch.object(j, "emit", slow_receipt),
                ):
                    stretch = await host.step(tid)
                if slow_dispatch:
                    self.assertEqual(phases[:2], ["action.dispatching", "part.reserved"])
                if wire.failure:
                    raise wire.failure
                self.assertEqual(
                    self.count() - before,
                    1,
                    (
                        stretch.finish,
                        stretch.errors,
                        len(wire.calls),
                        [
                            (a.data.get("reason"), a.data.get("refusals"))
                            for a in j.items("action").values()
                        ],
                        [
                            (a.data.get("state"), a.data.get("reason"))
                            for a in j.items("part").values()
                        ],
                    ),
                )
                self.assertEqual(len(self.native.rows("delivery")) - prior, 1)
                self.assertEqual(len(j.items("part")), 1)
                (part,) = [r.data for r in j.items("part").values()]
                self.assertEqual(part["state"], "unknown" if lost else "simulated")
                self.assertFalse(host.broker.running or gate.ledger.pending())
                action = j.get("action", stretch.jobs[0]).data
                self.assertEqual(action["attempts"], 1)
                self.assertNotIn("timeout", action)
                self.assertEqual(action["state"], "unknown" if lost else "finished")
                self.assertEqual(bool(action.get("pending")), lost)
                if lost or stop:
                    self.assertEqual(len(wire.calls), 1)
                    self.assertNotEqual(stretch.finish, "local_final")
                    if lost:
                        self.assertTrue(dm.outbound.blocked)
                    return
                self.assertEqual((stretch.finish, stretch.errors), ("local_final", []))
                self.assertEqual(len(wire.calls), 2)
                (reply,) = [m for m in wire.calls[1]["messages"] if m["role"] == "tool"]
                self.assertEqual(reply["tool_call_id"], request["id"])
                raw = json.loads(reply["content"])
                self.assertEqual(raw["rc"], 0)
                self.assertEqual(action["result"], hashed(raw))
                outcome = json.loads(raw["stdout"])
                expected = ["simulated", "withheld"] if multiple else ["simulated"]
                self.assertEqual(outcome["parts"], expected)
                if multiple:
                    self.assertEqual(outcome["reason"], "tool_expired")
                self.assertEqual(
                    (outcome["confirmed"], outcome["requested"]), (0, len(expected))
                )
                (effect,) = action["effects"]
                self.assertEqual(
                    (effect["operation"], effect["receipt"]), ("slack", hashed(outcome))
                )
                self.assertNotIn("This part must not be sent.", raw["stdout"])
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                self.assertFalse(
                    any(op == "chat.postMessage" for op, _ in self.web.calls)
                )

        self.drive(
            scenario,
            profile=profile(buffer_seconds=900),
            duration=720000,
            paired_dm=True,
            initiative_limit=1,
            reply_parts=2,
            tool_seconds=15,
            options={"workspace": True},
            clock={"monotonic": lambda: time.monotonic() + offset},
        )
