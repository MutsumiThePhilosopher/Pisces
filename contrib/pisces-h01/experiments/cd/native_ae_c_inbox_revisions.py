"""C: current and retired Inbox revisions under actual routing and admission."""
from dataclasses import replace
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
from test_managed_native import bash

from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


QUESTION = "Which current reading should be checked?"


class InboxRevisionWake(AsyncCase):
    def arm(self, variant):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        sensor = folder / "gauge.json"
        evidence = {"variant": variant}

        def reading(direction):
            sensor.write_text(json.dumps({"reading": direction}) + "\n")
            raw = self.native.append("observation", source="synthetic-instrument", content=f"Gauge points {direction}")
            with self.open() as runtime:
                return runtime.probe("gauge.json", "reading", refs=(raw,))

        west = reading("west")
        east = reading("east")

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Fixture setup")
            first = threads.open("Primary gauge review", delta={"open": [QUESTION]})
            other = threads.open("Secondary gauge review", delta={"open": [QUESTION]})
            before = {tid: threads.transition(tid, 1, "dormant", "repeated_material") for tid in (first, other)}
            initial = Observation("synthetic-gauge", "matching-reading", 1, journal.clock(),
                                  "Independently verified west.", "synthetic", coverage="covered",
                                  threads=(first,), refs=(west,))
            if variant == "final":
                head, winner = initial, first
            elif variant == "withdrawn":
                head = replace(initial, revision=2, phase="deleted", coverage="missing",
                               content="The source withdrew the previous measurement.", refs=())
                winner = None
            else:
                winner = other if variant == "retargeted" else first
                head = replace(initial, revision=2, phase="edited", content="Independently verified east.",
                               threads=(winner,), refs=(east,))

            async def offline(_packet, _activity, _wire):
                return bash("FINAL='Recorded the current input for review.'")

            provider.respond = offline
            async with Host(gate, self.native) as host:
                cog = Cognition(host)
                await gate.inbox.receive(initial)
                if head != initial:
                    await gate.inbox.receive(head)
                live = journal.get("stream", initial.stream, required=True)
                self.assertEqual(live.data["id"], head.id)
                while await gate.inbox.project(cog.route):
                    pass
                route_cursor = journal.get("cursor", "routing", required=True)
                current = journal.get("inbox", head.id, required=True)
                self.assertEqual(route_cursor.data["through"], current.data["ordinal"])
                self.assertIsNotNone(journal.get("inbox", initial.id))
                states = {}
                for label, tid in (("primary", first), ("secondary", other)):
                    thread, work = threads.get(tid)
                    self.assertEqual(work.data["material"]["open"], [QUESTION])
                    if tid == winner:
                        self.assertEqual(thread.data["state"], "runnable")
                        sources = journal.events[thread.ref]["refs"]
                        self.assertIn(current.ref, sources)
                        self.assertEqual(thread.version, 3)
                    else:
                        self.assertEqual(thread.ref, before[tid])
                    states[label] = dict(thread=tid, state=thread.data["state"], ref=thread.ref)
                await cog.opportunity()
                if winner:
                    self.assertIsNotNone(cog.foreground)
                    result = await cog.foreground
                    await cog.finish()
                    self.assertEqual((result.finish, result.code, result.errors), ("local_final", 0, []))
                    packet, _ = provider.calls[0]
                    self.assertEqual(packet.envelope["thread"], winner)
                    self.assertEqual(packet.manifest["shown"], [head.id])
                else:
                    self.assertIsNone(cog.foreground)
                self.assertEqual(len(provider.calls), int(winner is not None))
                self.assertFalse(gate.ledger.pending())
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                evidence.update(head=head.id, original=initial.id, head_ref=current.ref, wake=states,
                                provider_calls=len(provider.calls), routed_through=route_cursor.data["through"],
                                shown=provider.calls[0][0].manifest["shown"] if provider.calls else [], cold_replay=True)

        cfg = Scheduling(exploration=False, broadcast=False)
        self.drive(run, rounds=3, scheduling=cfg, options=dict(workspace=True))
        if path := os.environ.get("PISCES_AE_C_REVISIONS_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_current_final_wakes_primary_once(self):
        self.arm("final")

    def test_correction_wakes_with_current_version_only(self):
        self.arm("corrected")

    def test_retargeting_only_wakes_secondary(self):
        self.arm("retargeted")

    def test_withdrawal_leaves_both_dormant(self):
        self.arm("withdrawn")
