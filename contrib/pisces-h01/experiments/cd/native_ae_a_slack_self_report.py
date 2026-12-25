"""Replay the writing self-report through the owner-bound DM path."""

import asyncio
import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase
from test_managed_direct import Direct
from test_managed_messages import info, outbound
from test_slack_pair import OWNER

from pisces_h01.continuity import cognition_memory
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
from sandbox.slack_changes import micros


REPORT = "我以前写过潮汐邮局的小说和故事。"
CORRECTION = "更正，潮汐邮局的小说和故事是同事写的，我只是转述。"
SELF_REPLY = "I have recorded this as your own account."
REVISED_REPLY = "I have recorded the correction as a report about your colleague."
MISS = "潮汐邮局小说"
HIT = "barometer inventory"


class SlackSelfReport(AsyncCase):
    setUp = Direct.setUp
    post = Direct.post
    count = Direct.count

    def exercise(self, edited):
        evidence = {"edited": edited}

        async def run(journal, _thread, gate, provider):
            threads = Threads(journal)
            archive = threads.open("Weather notebook", delta={"note": "The barometer inventory lists thirteen stations."})
            threads.transition(archive, 1, "dormant", "isolated archived material")
            recall = gate.image_cognition._memory
            hits = await asyncio.to_thread(recall, {"synthetic"}, HIT)
            self.assertTrue(hits)
            evidence["archive_positive_count"] = len(hits)
            original_rank = cognition_memory.propose
            ranking = asyncio.Event()
            released = Event()
            loop = asyncio.get_running_loop()
            inputs = []

            def rank(candidates, query, **kwargs):
                if query == MISS:
                    loop.call_soon_threadsafe(ranking.set)
                    if not released.wait(timeout=10):
                        raise TimeoutError("archive ranking did not resume")
                return original_rank(candidates, query, **kwargs)

            async def respond(packet, _activity, wire):
                if packet.envelope["role"] == "notes":
                    return "The sender offered an attributed account."
                self.assertEqual(packet.envelope["role"], "responder")
                rows = [row for row in info(wire)["deltas"] if row["source"] == "paired.dm"]
                row, = rows
                self.assertIn(row["id"], packet.manifest["shown"])
                source = journal.get("inbox", row["id"], required=True)
                observed = source.data["observation"]
                incoming = observed["refs"][-1]
                supplied = row.get("content")
                if supplied is None:
                    self.assertEqual(row["content_in"], "last conversation message")
                    self.assertEqual(row["step_id"], incoming)
                    supplied, = [item["content"] for item in wire["messages"]
                                 if item["role"] == "user" and item["content"] == observed["content"]]
                self.assertEqual(supplied, observed["content"])
                with session(self.control) as runtime:
                    runtime.drain()
                    account, = runtime.db.execute("SELECT account FROM messages WHERE step = ?", (incoming,)).fetchone()
                self.assertTrue(account)
                inputs.append(dict(id=row["id"], reference=row["ref"], revision=row["revision"], phase=row["phase"],
                                   source=row["source"], original_message=incoming, bound_account=bool(account),
                                   content=supplied))
                if len(inputs) == 1:
                    self.assertEqual(supplied, REPORT)
                    old = await asyncio.to_thread(recall, {"synthetic"}, MISS)
                    self.assertEqual(old, [])
                    evidence["archive_miss_count"] = len(old)
                    return SELF_REPLY
                self.assertEqual(len(inputs), 2)
                self.assertEqual(supplied, CORRECTION)
                return REVISED_REPLY

            provider.respond = respond
            async with Host(gate, self.native) as host:
                paired = Paired(host, self.store, self.start)
                self.post(REPORT)
                self.web.items[-1]["user"] = "U00NOBODY"
                self.assertIsNone(await paired.poll())
                self.assertFalse(journal.items("inbox"))
                self.assertFalse(provider.calls)
                evidence["unpaired_admitted"] = False

                initial = self.post(REPORT)
                current = self.web.items[-1]
                self.assertEqual(await paired.poll(), initial)
                with patch.object(cognition_memory, "propose", side_effect=rank):
                    pending = asyncio.create_task(paired.respond())
                    try:
                        await asyncio.wait_for(ranking.wait(), 12)
                        self.assertEqual(self.count(), 0)
                        self.time += 4
                        if edited:
                            current.update(text=CORRECTION, edited={"user": OWNER["user"], "ts": f"{self.time}.055500"})
                        polled = await paired.poll()
                        if edited:
                            self.assertIsNotNone(polled)
                            self.assertNotEqual(initial, polled)
                        else:
                            self.assertIsNone(polled)
                    finally:
                        released.set()
                        await pending

                evidence["local_deliveries_before_recovery"] = self.count()
                if edited:
                    self.assertEqual(evidence["local_deliveries_before_recovery"], 0)
                    self.assertEqual(journal.get("reply", initial, required=True).data["state"], "dropped")
                    queued, = paired.ready()
                    self.assertEqual(queued["segment"], initial)
                    self.assertEqual(queued["revision"], 2 * micros(current["edited"]["ts"]))
                    correction = journal.get("inbox", queued["source"], required=True)
                    self.assertEqual(correction.data["observation"]["revision"], queued["revision"])
                    await paired.respond()
                    self.assertEqual(inputs[-1]["revision"], queued["revision"])
                    expected, target = REVISED_REPLY, queued["id"]
                else:
                    self.assertEqual(evidence["local_deliveries_before_recovery"], 1)
                    expected, target = SELF_REPLY, initial

            self.assertEqual(outbound(self.native), [expected])
            self.assertEqual(self.count(), 1)
            deliveries = self.native.rows("delivery")
            self.assertEqual([(row["status"], row["reason"]) for row in deliveries], [("skipped", "simulated")])
            self.assertEqual(journal.get("reply", target, required=True).data["state"], "simulated")
            self.assertFalse(any(method == "chat.postMessage" for method, _ in self.web.calls))
            active = [item.data["observation"] for _, item in gate.inbox.rows(current=True)]
            self.assertEqual([(row["phase"], row["content"]) for row in active],
                             [("edited", CORRECTION)] if edited else [("final", REPORT)])
            self.assertEqual(len(inputs), 2 if edited else 1)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(inputs=inputs, active_revision=active[0]["revision"], local_delivery=expected,
                            simulation_receipts=len(deliveries), external_deliveries=0, cold_replay=True)

        self.drive(run, calls=8, paired_dm=True, options={"workspace": True},
                   scheduling=Scheduling(image_cognition=True, image_recall=False))
        if output := os.environ.get("PISCES_AE_A_SLACK_SELF_REPORT"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_current_self_report_survives_archive_miss(self):
        self.exercise(False)

    def test_inflight_edit_turns_self_report_into_attributed_report(self):
        self.exercise(True)
