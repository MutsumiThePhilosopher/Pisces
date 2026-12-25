"""Previously presented, exact receipts may only suppress a repeat-induced wake."""
from asyncio import Event, run
from dataclasses import replace
from types import SimpleNamespace

from continuity_fixture import AsyncCase, invoke
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class SampleReplay(AsyncCase):
    def test_changes_or_unseen_carriers_can_reopen_a_repetitive_task(self):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        (folder / "gauge.json").write_text('{"direction":"west"}\n')
        with self.open() as runtime:
            measurement = runtime.probe("gauge.json", "direction")
        untyped = self.native.append("observation", source="ordinary", content="Check the reported direction.")

        async def run(journal, base, gate, _provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Fixture setup")
            cog = Cognition(SimpleNamespace(g=gate, authorize=None, wake=Event()))
            for name in ("unseen", "correction", "retasked", "untyped"):
                thread = threads.open(f"Inspect the {name} gauge", delta={"questions": ["What is the current direction?"]})
                ref = untyped if name == "untyped" else measurement
                original = Observation("synthetic.gauge", name, 1, journal.clock(), "Readout: west.", "synthetic",
                                       coverage="covered", refs=(ref,), threads=(thread,))
                await gate.inbox.receive(original)
                if name != "unseen":
                    presented = await gate.submit(invoke(thread))
                    self.assertTrue(presented.usable)
                    unit = journal.get("unit", presented.id, required=True)
                    self.assertEqual(unit.data["manifest"]["shown"], [original.id])
                    while await gate.inbox.project(cog.route):
                        pass
                if name == "retasked":
                    current = threads.get(thread)[0]
                    threads.revise(thread, current.version, {"goal": "Verify remaining evidence for a different route"})
                current = threads.get(thread)[0]
                threads.transition(thread, current.version, "dormant", "repeated_material")
                text = "Readout: west. Marker corrected." if name == "correction" else original.content
                updated = replace(original, revision=2, phase="edited", content=text)
                await gate.inbox.receive(updated)
                while await gate.inbox.project(cog.route):
                    pass
                current = threads.get(thread)[0]
                self.assertEqual((current.data["state"], current.data["reason"]), ("runnable", "linked_input"), name)
                self.assertEqual([ident for ident, _ in gate.inbox.relevant(thread)], [updated.id])
                threads.transition(thread, current.version, "archived", "Checked wake")
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(run, scheduling=Scheduling(exploration=False), options=dict(workspace=True))

    def test_presented_sample_survives_owner_change_without_hiding_inbox(self):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        (folder / "gauge.json").write_text('{"direction":"west"}\n')
        with self.open() as runtime:
            old_read = runtime.probe("gauge.json", "direction")
        cfg = Scheduling(exploration=False)

        async def exercise():
            async with self.env(scheduling=cfg, options=dict(workspace=True)) as (journal, thread, gate, _):
                original = Observation("synthetic.gauge", "route", 1, journal.clock(), "Readout: west.",
                                       "synthetic", coverage="covered", refs=(old_read,), threads=(thread,))
                await gate.inbox.receive(original)
                sent = await gate.submit(invoke(thread))
                self.assertTrue(sent.usable)
                first_epoch = journal.epoch
                Threads(journal).transition(thread, journal.get("thread", thread).version,
                                           "dormant", "repeated_material")

            async with self.env(journal=Journal(self.control), scheduling=cfg,
                                options=dict(workspace=True)) as (journal, _, gate, provider):
                self.assertGreater(journal.epoch, first_epoch)
                cognition = Cognition(SimpleNamespace(g=gate, authorize=None, wake=Event()))
                relay = replace(original, segment="relay", occurred=journal.clock())
                await gate.inbox.receive(relay)
                while await gate.inbox.project(cognition.route):
                    pass
                self.assertEqual(journal.get("thread", thread, required=True).data["state"], "dormant")
                self.assertEqual([ident for ident, _ in gate.inbox.relevant(thread)], [relay.id])
                self.clock.advance(1)
                with self.open() as runtime:
                    current_read = runtime.probe("gauge.json", "direction")
                self.assertNotEqual(current_read, old_read)
                fresh = replace(original, segment="fresh", occurred=journal.clock(), refs=(current_read,))
                await gate.inbox.receive(fresh)
                while await gate.inbox.project(cognition.route):
                    pass
                self.assertEqual(journal.get("thread", thread, required=True).data["state"], "runnable")
                result = await gate.submit(invoke(thread))
                self.assertTrue(result.usable)
                packet, _ = provider.calls[0]
                self.assertEqual(packet.manifest["shown"], [relay.id, fresh.id])
                self.assertEqual(replay(self.control).checksum(), journal.checksum())

        run(exercise())
