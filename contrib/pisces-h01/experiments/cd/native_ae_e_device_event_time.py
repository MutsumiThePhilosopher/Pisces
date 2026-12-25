"""Trace actual worker event times through signed Inbox and the next native frame."""

import asyncio
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns
from unittest.mock import patch

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_workspace import continuity

from experiments.cd.native_ae_e import APP, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01.continuity.desktop_bridge import DesktopBridge, Permit, SENSOR
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host


class DeviceEventTime(AsyncCase):
    def test_real_event_time_and_unstamped_gap(self):
        evidence = {}

        async def run(journal, thread, gate, provider):
            root = self.home / "worker"
            root.mkdir()
            signals = {name: root / f"{name}.signal" for name in ("rear", "front")}
            apps = [Application(name, (sys.executable, "-u", "-c", APP, str(signal), str(root / f"{name}.received")))
                    for name, signal in signals.items()]
            held, release, paused, resume = (asyncio.Event() for _ in range(4))
            pause = False
            receipts, entered = {}, []

            async def model(packet, _activity, wire):
                entered.append((packet, continuity(wire)))
                if len(entered) == 1:
                    held.set()
                    await asyncio.wait_for(release.wait(), 25)
                return bash("FINAL='Checked the signed desktop observations.'")

            provider.respond = model
            async with Client(root, apps) as desk:
                async def device(since=None):
                    return await asyncio.to_thread(desk.observe, since=since)

                async def ready():
                    return "Fixture ready" in str((await device())["screen"]["rows"])

                rear = await asyncio.to_thread(desk.open, "rear")
                await until(ready)
                front = await asyncio.to_thread(desk.open, "front")
                await until(ready)
                bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, tuple(signals)),
                                       guard=lambda: True, projector=view)
                receive, sample = gate.inbox.receive, bridge.sample

                async def capture(observation):
                    ident = await receive(observation)
                    if observation.source == SENSOR:
                        receipts[json.loads(observation.content)["sequence"]] = (ident, monotonic_ns())
                    return ident

                async def sampling():
                    if pause:
                        paused.set()
                        await resume.wait()
                    return await sample()

                async def caught_up():
                    return bridge.cursor == (await device())["sequence"]

                async def received(sequence):
                    return receipts.get(sequence)

                async def read_screen():
                    before = (await device())["sequence"]
                    triggered = monotonic_ns()
                    signals["rear"].touch()

                    async def painted():
                        raw = await device(since=before)
                        self.assertFalse(raw["gap"])
                        shots = [event for event in raw["events"] if event["kind"] == "screen" and event["window"] == rear]
                        return shots[0] if shots else None

                    event = await until(painted)
                    ident, received_at = await until(lambda: received(event["seq"]))
                    entry = journal.get("inbox", ident, required=True)
                    raw = entry.data["observation"]
                    data = json.loads(raw["content"])
                    self.assertEqual((raw["coverage"], raw["threads"]), ("sample", [thread]))
                    self.assertEqual((data["kind"], data["window"], data["revision"]), ("screen", rear, event["revision"]))
                    self.assertNotIn("Independent synthetic repaint", raw["content"])
                    self.assertLessEqual(triggered, event["time_monotonic_ns"])
                    self.assertLessEqual(event["time_monotonic_ns"], received_at)
                    return dict(source=str(event["time_monotonic_ns"]), journal_time=data.get("time_monotonic_ns"),
                                seq=event["seq"], inbox_id=ident, ref=entry.ref, revision=event["revision"],
                                device_to_inbox_ms=round((received_at-event["time_monotonic_ns"]) / 1_000_000, 3))

                with patch.object(gate.inbox, "receive", side_effect=capture), patch.object(bridge, "sample", side_effect=sampling):
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        await until(caught_up)
                        pending = asyncio.create_task(host.step(thread))
                        try:
                            await asyncio.wait_for(held.wait(), 12)
                            first = await read_screen()
                            pause = True
                            await asyncio.wait_for(paused.wait(), 5)
                            base = bridge.cursor
                            for index in range(160):
                                await asyncio.to_thread(desk.switch, rear if index % 2 == 0 else front)
                            lost = await device(since=base)
                            self.assertTrue(lost["gap"])
                            self.assertEqual(lost["sequence"] - base, 160)
                            resume.set()
                            gap_id, _ = await until(lambda: received(lost["sequence"]))
                            raw = journal.get("inbox", gap_id, required=True)
                            gap = json.loads(raw.data["observation"]["content"])
                            self.assertEqual((raw.data["observation"]["coverage"], gap["kind"]), ("missing", "gap"))
                            self.assertNotIn("time_monotonic_ns", gap)
                            last = await read_screen()
                            self.assertFalse(pending.done())
                        finally:
                            resume.set()
                            release.set()
                            completed = await pending
                        self.assertEqual((completed.finish, completed.code, completed.errors), ("local_final", 0, []))
                        following = await host.step(thread)
                        self.assertEqual((following.finish, following.code, following.errors), ("local_final", 0, []))
                        packet, context = entered[-1]
                        deltas = {item["id"]: item for item in context["deltas"]}
                        self.assertTrue({first["inbox_id"], gap_id, last["inbox_id"]} <= set(packet.manifest["shown"]))
                        for row in (first, last):
                            row["wire_time"] = json.loads(deltas[row["inbox_id"]]["content"]).get("time_monotonic_ns")
                        self.assertEqual(deltas[gap_id]["coverage"], "missing")
                        self.assertNotIn("time_monotonic_ns", json.loads(deltas[gap_id]["content"]))
                    self.assertIsNone(bridge.fault)

            self.assertLess(int(first["source"]), int(last["source"]))
            self.assertLess(first["seq"], gap["sequence"])
            self.assertLess(gap["sequence"], last["seq"])
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            self.assertFalse(gate.ledger.pending())
            evidence.update(samples=[first, last], gap=gap, model_calls=len(entered), cold_replay=True)

        self.drive(run, calls=6, rounds=3, options={"workspace": True})
        if output := os.environ.get("PISCES_AE_E_EVENT_TIME"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")
        for sample in evidence["samples"]:
            self.assertEqual((sample["journal_time"], sample["wire_time"]), (sample["source"], sample["source"]))
