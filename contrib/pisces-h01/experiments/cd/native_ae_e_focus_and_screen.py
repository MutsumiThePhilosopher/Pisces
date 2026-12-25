"""Check that the latest focus survives a same-window redraw in one sample."""

import asyncio
import json
import os
from pathlib import Path
import sys

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_workspace import continuity

from experiments.cd.native_ae_e import APP, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01.continuity.desktop_bridge import DesktopBridge, Permit
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host


class FocusAndScreen(AsyncCase):
    def test_latest_focus_with_same_window_redraw(self):
        evidence = {}

        async def run(journal, thread, gate, provider):
            root = self.home / "worker"
            root.mkdir()
            signals = {name: root / f"{name}.signal" for name in ("rear", "front")}
            apps = [Application(name, (sys.executable, "-u", "-c", APP, str(signal), str(root / f"{name}.received")))
                    for name, signal in signals.items()]
            held, release = asyncio.Event(), asyncio.Event()
            calls = []

            async def model(packet, _activity, wire):
                calls.append((packet, continuity(wire)))
                if len(calls) == 1:
                    held.set()
                    await asyncio.wait_for(release.wait(), 18)
                return bash("FINAL='Reviewed the local desktop updates.'")

            provider.respond = model
            async with Client(root, apps) as desk:
                async def device(since=None):
                    return await asyncio.to_thread(desk.observe, since=since)

                async def ready():
                    return "Fixture ready" in str((await device())["screen"]["rows"])

                async def sample_records():
                    records = {}
                    for ident in await bridge.sample():
                        entry = journal.get("inbox", ident, required=True)
                        row = entry.data["observation"]
                        self.assertEqual((row["coverage"], row["threads"]), ("sample", [thread]))
                        self.assertNotIn("Independent synthetic repaint", row["content"])
                        records[ident] = json.loads(row["content"])
                    return records

                rear = await asyncio.to_thread(desk.open, "rear")
                await until(ready)
                front = await asyncio.to_thread(desk.open, "front")
                await until(ready)
                bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, tuple(signals)),
                                       guard=lambda: True, projector=view)
                await bridge.sample()

                async with Host(gate, self.native) as host:
                    pending = asyncio.create_task(host.step(thread))
                    try:
                        await asyncio.wait_for(held.wait(), 10)
                        await asyncio.to_thread(desk.switch, rear)
                        control_source = await device(bridge.cursor)
                        control = await sample_records()
                        self.assertEqual([row["kind"] for row in control.values()], ["focus"])
                        self.assertEqual(next(iter(control.values()))["window"], rear)

                        for target in (front, rear, front):
                            await asyncio.to_thread(desk.switch, target)
                        signals["front"].touch()

                        async def painted():
                            raw = await device(bridge.cursor)
                            self.assertFalse(raw["gap"])
                            return raw if any(e["kind"] == "screen" and e["window"] == front
                                              for e in raw["events"]) else None

                        merged_source = await until(painted)
                        self.assertEqual([e["window"] for e in merged_source["events"] if e["kind"] == "focus"],
                                         [front, rear, front])
                        merged = await sample_records()
                        self.assertFalse(pending.done())
                    finally:
                        release.set()
                        completed = await pending
                    self.assertEqual((completed.finish, completed.code, completed.errors), ("local_final", 0, []))
                    following = await host.step(thread)
                    self.assertEqual((following.finish, following.code, following.errors), ("local_final", 0, []))

            packet, context = calls[-1]
            deltas = {row["id"]: json.loads(row["content"]) for row in context["deltas"] if row["id"] in control | merged}
            self.assertTrue((control | merged).keys() <= set(packet.manifest["shown"]))
            self.assertEqual(deltas, control | merged)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            self.assertFalse(gate.ledger.pending())
            evidence.update(control_record=next(iter(control.values())), control_source=control_source["events"][-1],
                            control_epoch=control_source["focus_epoch"], merged_records=list(merged.values()),
                            merged_source=merged_source["events"], merged_epoch=merged_source["focus_epoch"],
                            cold_replay=True, model_calls=len(calls))

        self.drive(run, calls=6, rounds=3, options={"workspace": True})
        if output := os.environ.get("PISCES_AE_E_FOCUS_SCREEN"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

        focus, screen = evidence["merged_records"]
        raw_focus = [record for record in evidence["merged_source"] if record["kind"] == "focus"][-1]
        raw_screen = evidence["merged_source"][-1]
        self.assertEqual([focus["kind"], screen["kind"]], ["focus", "screen"])
        self.assertEqual(focus["window"], raw_focus["window"])
        self.assertEqual(focus["focus_epoch"], evidence["merged_epoch"])
        self.assertEqual(evidence["control_record"]["focus_epoch"], evidence["control_epoch"])
        self.assertEqual(screen["revision"], raw_screen["revision"])
        for actual, raw in ((focus, raw_focus), (screen, raw_screen), (evidence["control_record"], evidence["control_source"])):
            self.assertEqual((actual["generation"], actual["sequence"], actual["window"], actual["time_monotonic_ns"]),
                             (raw["generation"], raw["seq"], raw["window"], str(raw["time_monotonic_ns"])))
