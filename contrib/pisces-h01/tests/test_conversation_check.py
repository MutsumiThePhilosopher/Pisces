"""Factual continuity across autonomous wakes without replaying private messages."""

import json
from types import SimpleNamespace

import test_managed_direct as direct
from continuity_fixture import AsyncCase
from test_managed_messages import info
from test_managed_native import bash

from pisces_h01.codec import hashed
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.feedback import recent_checks
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from sandbox.period_echo import verified_pair


class ConversationCheck(AsyncCase):
    setUp = direct.Direct.setUp
    post = direct.Direct.post
    count = direct.Direct.count

    def test_same_inbox_across_threads_then_invalidate_on_arrival(self):
        private = direct.nonce(8)
        answer = direct.nonce(8)
        reads = []
        versions = []

        async def scenario(j, thread, gate, provider):
            async def respond(packet, activity, body):
                role = packet.envelope["role"]
                data = info(body)
                previous = data.get("conversation_check")
                if role != "monolith":
                    self.assertIsNone(previous)
                    if role == "responder":
                        return "A fresh answer." if reads else "I found " + answer + "."
                    return "No additions."
                reads.append(previous)
                versions.append((packet.envelope["readset"].get(CONVERSATION),
                                 data["communication"]["version"],
                                 data.get("changed_since_workset", {}).get(CONVERSATION)))
                if previous:
                    self.assertNotIn(private, json.dumps(previous))
                    self.assertNotIn(answer, json.dumps(previous))
                    self.assertEqual(previous["direct_reply"], "simulated")
                    markers = [
                        m
                        for m in packet.manifest["included"]
                        if m["kind"] == "conversation_check"
                    ]
                    self.assertEqual(len(markers), 1)
                    self.assertEqual(len(markers[0]["refs"]), previous["checks"] + 1)
                    self.assertEqual(markers[0]["hash"], hashed(previous))
                    self.assertEqual(data["communication"]["operation"], "share")
                if len(reads) in (1, 2):
                    return bash("continuity conversation")
                if len(reads) == 3:
                    return bash("FINAL='I checked the exchange.'")
                return bash("FINAL='Moving on.'")

            provider.respond = respond
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await dm.poll()
                with self.store.locked():
                    gate.compiler.pair_digest = verified_pair(
                        self.store, j.instance, self.store.verify()["binding"]
                    )
                self.assertTrue(gate.compiler.pair_digest)
                other = Threads(j).open("A separate job")
                Threads(j).revise(other, 1, dict(note="Earlier work"),
                                  versions={CONVERSATION: gate.inbox.deps.version(CONVERSATION)})
                self.post("A question about " + private)
                await dm.poll()
                await dm.respond()
                self.assertEqual(self.count(), 1)
                result = await host.step(thread)
                self.assertEqual(result.finish, "local_final")
                self.assertEqual(len(reads), 3)
                self.assertIsNone(reads[0])
                self.assertTrue(all(reads[1:]))
                self.assertEqual([x["checks"] for x in reads[1:]], [1, 2])
                self.assertEqual(reads[2]["last_check"], "this_wake")
                inv = SimpleNamespace(role="monolith", thread=other, segment=result.id)
                version = gate.inbox.deps.version(CONVERSATION)
                binding = gate.compiler.pair_digest

                def check(identity=binding, target=provider.profile, revision=version):
                    return recent_checks(j, gate.grant, inv, identity, target, revision)

                self.assertEqual(check()[0]["checks"], 2)
                self.assertIsNone(check(identity=hashed("another pair")))
                self.assertIsNone(check(target=SimpleNamespace(domains=())))
                self.assertIsNone(check(revision=version + 1))
                self.assertEqual((await host.step(other)).finish, "local_final")
                self.assertEqual(reads[-1]["last_check"], "earlier_wake")
                self.assertEqual(reads[-1]["checks"], 2)
                for marker, (rev, offered, _) in zip(reads[1:], versions[1:]):
                    self.assertEqual(marker.get("checked_at_version"), version)
                    self.assertEqual(marker.get("direct_reply_version"), version)
                    self.assertEqual((rev, offered), (version, version))
                self.assertNotIn("workset_change", reads[1])
                # The saved work predates the DM, but the latest history
                # check already used the updated revision.
                delta = versions[-1][2]
                self.assertEqual(delta["current"], version)
                self.assertLess(delta["previous"], version)
                self.assertEqual(reads[-1]["workset_change"], "checked_at_current_version")
                fresh = self.post("A fresh question")
                await dm.poll()
                self.assertIsNone(check(revision=gate.inbox.deps.version(CONVERSATION)))
                await dm.respond()
                item = j.get("reply", fresh, required=True).data
                self.assertEqual(
                    (item["state"], item.get("reason")), ("simulated", None)
                )
                self.assertEqual(self.count(), 2)
                self.assertEqual((await host.step(other)).finish, "local_final")
                self.assertIsNone(reads[-1])
                self.assertEqual(len(reads), 5)
                self.assertEqual(self.count(), 2)
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(
            scenario,
            calls=20,
            paired_dm=True,
            initiative_limit=2,
            tool_seconds=20,
            options={"workspace": True},
        )
