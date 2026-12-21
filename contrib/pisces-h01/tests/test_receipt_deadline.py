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

    def exercise(self, *, multiple=False, lost=False, stop=False):
        message = "I found the map."
        if multiple:
            message += "\n[[next]]\nThis part must not be sent."
        request = call("sandbox_job", literal("share", message))
        offset = 0
        original = Outbound._post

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

                def delayed(owner, intent, text, check, proof):
                    nonlocal offset
                    outcome = original(owner, intent, text, check, proof)
                    self.assertEqual(outcome, "simulated")
                    offset += gate.grant.tool_seconds + 4
                    if stop:
                        (job,) = host.broker.running.values()
                        job.cancelled = True
                    if lost:
                        raise TimeoutError("acknowledgement lost")
                    return outcome

                with patch.object(Outbound, "_post", delayed):
                    stretch = await host.step(tid)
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
