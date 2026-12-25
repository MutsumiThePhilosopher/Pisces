"""A §10.1: paired source races on the real native effect path."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase, message
from test_managed_native import bash

from pisces_h01.continuity import cognition_memory
from pisces_h01.continuity.actions import Job
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


CLAIM = "writer.claim"
OTHER = "separate.reading"
QUERY = "coral novelette zirconium"
REPORT = "I wrote a coral novelette. Keep this as my own report."
OTHER_INPUT = "A separate gauge report. Keep this on its own subject."
DRAFT = "There is no writing history."


class SourceRace(AsyncCase):
    def exercise(self, boundary, related):
        evidence = {}
        self.assertEqual(len(REPORT.encode()), len(OTHER_INPUT.encode()))

        async def run(journal, thread, gate, provider):
            ts = Threads(journal)
            archive = ts.open("Old archive", delta=dict(note="A rainfall inventory for prior years."))
            ts.transition(archive, 1, "dormant", "stored archive")
            write = self.native.work / "old-draft.txt"
            source = replace(message(thread, "new-source", REPORT if related else OTHER_INPUT,
                                     affects=(CLAIM if related else OTHER,)),
                             source="synthetic.user.report" if related else "synthetic.instrument")
            lookup_started = asyncio.Event()
            release = Event()
            rank = cognition_memory.propose
            loop = asyncio.get_running_loop()

            def held_rank(candidates, query, **kwargs):
                if query == QUERY:
                    loop.call_soon_threadsafe(lookup_started.set)
                    if not release.wait(timeout=8):
                        raise TimeoutError("archive rank never released")
                return rank(candidates, query, **kwargs)

            async def receive_while_searching():
                self.assertNotIn("inbox", evidence)
                with patch.object(cognition_memory, "propose", side_effect=held_rank):
                    lookup = asyncio.create_task(asyncio.to_thread(gate.image_cognition._memory,
                                                                    {"synthetic"}, QUERY))
                    try:
                        await asyncio.wait_for(lookup_started.wait(), 7)
                        self.assertEqual(await gate.inbox.receive(source), source.id)
                    finally:
                        release.set()
                    self.assertEqual(await lookup, [])
                row = journal.get("inbox", source.id, required=True)
                self.assertEqual(row.data["observation"]["content"], source.content)
                self.assertEqual(row.data["observation"]["source"], source.source)
                self.assertEqual(journal.events[row.ref]["kind"], "inbox.ingested")
                evidence.update(inbox=row.ref, archive_results=0, source_type=source.source)

            old_draft = []

            async def respond(packet, _activity, _wire):
                if old_draft:
                    return bash("FINAL='Keep the source attached for review.'")
                self.assertIn(CLAIM, packet.envelope["readset"])
                old_draft.append(packet.envelope["request"])
                if boundary == "computing":
                    await receive_while_searching()
                return bash(f"printf '%s' '{DRAFT}' > old-draft.txt\nFINAL='draft proposed'")

            async with Host(gate, self.native) as host:
                provider.respond = respond
                original_propose = host.broker.propose
                original_publish = Job.publish

                async def proposed(*args, **kwargs):
                    if "inbox" not in evidence:
                        self.assertEqual(journal.get("unit", old_draft[0]).data["state"], "completed")
                        await receive_while_searching()
                    return await original_propose(*args, **kwargs)

                async def published(job, stage):
                    if "inbox" not in evidence:
                        self.assertEqual(journal.get("action", job.id).data["state"], "running")
                        self.assertTrue(await asyncio.to_thread(stage.compare))
                        self.assertFalse(write.exists())
                        await receive_while_searching()
                    return await original_publish(job, stage)

                if boundary == "before_action":
                    with patch.object(host.broker, "propose", side_effect=proposed):
                        first = await host.step(thread, dependencies=(CLAIM,))
                elif boundary == "before_publish":
                    with patch.object(Job, "publish", published):
                        first = await host.step(thread, dependencies=(CLAIM,))
                else:
                    first = await host.step(thread, dependencies=(CLAIM,))
                self.assertIn("inbox", evidence)
                prior_actions = [row.data for row in journal.items("action").values()
                                 if row.data["request"] == old_draft[0]]
                if related:
                    self.assertFalse(write.exists(), first)
                    self.assertTrue(all(row["state"] in ("rejected", "cancelled") for row in prior_actions))
                    self.assertFalse(any(row.get("published") for row in prior_actions))
                else:
                    self.assertEqual(write.read_text(), DRAFT)
                    self.assertEqual([row["state"] for row in prior_actions], ["finished"])
                    self.assertEqual((first.finish, first.code), ("local_final", 0))

                def delivered():
                    return [pkt for pkt, wire in provider.calls
                            if source.id in pkt.manifest["shown"] and source.content in str(wire)]

                if not delivered():
                    await host.step(thread, dependencies=(CLAIM,))
                self.assertTrue(delivered())
                self.assertNotIn(source.id, provider.calls[0][0].manifest["shown"])
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(boundary=boundary, related=related, prior_request=old_draft[0],
                            shown_request=delivered()[-1].envelope["request"],
                            actions=[row["state"] for row in prior_actions], old_draft_published=write.exists())

        self.drive(run, calls=6, options={"workspace": True},
                   scheduling=Scheduling(image_cognition=True, image_recall=False))
        if output := os.environ.get("PISCES_AE_A_EVIDENCE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_related_while_computing(self):
        self.exercise("computing", True)

    def test_unrelated_while_computing(self):
        self.exercise("computing", False)

    def test_related_before_action(self):
        self.exercise("before_action", True)

    def test_unrelated_before_action(self):
        self.exercise("before_action", False)

    def test_related_before_publish(self):
        self.exercise("before_publish", True)

    def test_unrelated_before_publish(self):
        self.exercise("before_publish", False)
