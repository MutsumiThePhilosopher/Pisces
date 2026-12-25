"""Quantify the native desktop sensor path and its actual bounded device buffer."""
import asyncio
import json
import os
from pathlib import Path
from statistics import median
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


REFRESHES = 12
DEVICE_LIMIT = 128
BURST = 160


def milliseconds(ns):
    return round(ns / 1_000_000, 3)


class DesktopSensor(AsyncCase):
    def measure(self, mode):
        evidence = {"mode": mode, "device_buffer_limit": DEVICE_LIMIT}

        async def run(journal, thread, gate, provider):
            root = self.home / "sensor-data"
            root.mkdir()
            signal = {name: root / f"{name}.signal" for name in ("front", "rear")}
            apps = [Application(name, (sys.executable, "-u", "-c", APP,
                                       str(signal[name]), str(root / f"{name}.received"))) for name in signal]
            held, release = asyncio.Event(), asyncio.Event()
            sampling_paused, sampling_released = asyncio.Event(), asyncio.Event()
            captured = {}
            wire = []

            async def model(packet, _activity, body):
                context = continuity(body)
                wire.append((packet, context))
                if mode != "idle" and len(wire) == 1:
                    held.set()
                    await asyncio.wait_for(release.wait(), 25)
                return bash("FINAL='Sensor fixture checkpoint'")

            provider.respond = model
            async with Client(root, apps) as desk:
                async def device(since=None):
                    return await asyncio.to_thread(desk.observe, since=since)

                async def ready():
                    state = await device()
                    return "Fixture ready" in str(state["screen"]["rows"])

                rear = await asyncio.to_thread(desk.open, "rear")
                await until(ready)
                front = await asyncio.to_thread(desk.open, "front")
                await until(ready)
                bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, tuple(signal)),
                                       guard=lambda: True, projector=view)
                receive = gate.inbox.receive
                sample = bridge.sample
                pause = False

                async def observe_append(item):
                    ident = await receive(item)
                    if item.source == SENSOR:
                        sequence = json.loads(item.content)["sequence"]
                        self.assertNotIn(sequence, captured)
                        captured[sequence] = (monotonic_ns(), ident)
                    return ident

                async def pause_sampling():
                    if pause:
                        sampling_paused.set()
                        await sampling_released.wait()
                    return await sample()

                async def caught_up():
                    return bridge.cursor == (await device())["sequence"]

                async def recorded(sequence):
                    return captured.get(sequence)

                async def background_refresh():
                    baseline = (await device())["sequence"]
                    triggered = monotonic_ns()
                    signal["rear"].touch()

                    async def physical():
                        state = await device(since=baseline)
                        self.assertFalse(state["gap"])
                        events = [e for e in state["events"] if e["kind"] == "screen" and e["window"] == rear]
                        return events[0] if events else None

                    event = await until(physical)
                    sequence = event["seq"]
                    completed, ident = await until(lambda: recorded(sequence))
                    raw = journal.get("inbox", ident, required=True)
                    observation = raw.data["observation"]
                    self.assertEqual(observation["coverage"], "sample")
                    self.assertEqual(observation["threads"], [thread])
                    self.assertEqual(json.loads(observation["content"])["window"], rear)
                    self.assertNotIn("Independent synthetic repaint", observation["content"])
                    self.assertLessEqual(triggered, event["time_monotonic_ns"])
                    self.assertLessEqual(event["time_monotonic_ns"], completed)
                    return dict(sequence=sequence, ref=raw.ref, inbox_id=ident,
                                device_to_inbox_ms=milliseconds(completed-event["time_monotonic_ns"]),
                                trigger_to_inbox_ms=milliseconds(completed-triggered))

                async def overflow():
                    nonlocal pause
                    pause = True
                    await asyncio.wait_for(sampling_paused.wait(), 5)
                    baseline = bridge.cursor
                    self.assertEqual(baseline, (await device())["sequence"])
                    for n in range(BURST):
                        await asyncio.to_thread(desk.switch, rear if n % 2 == 0 else front)
                    gap = await device(since=baseline)
                    self.assertTrue(gap["gap"])
                    self.assertEqual(gap["events"], [])
                    retained = await device(since=gap["sequence"]-DEVICE_LIMIT)
                    self.assertFalse(retained["gap"])
                    self.assertEqual(len(retained["events"]), DEVICE_LIMIT)
                    self.assertEqual(gap["sequence"]-baseline, BURST)
                    self.assertNotIn(gap["sequence"], captured)
                    sampling_released.set()
                    _, ident = await until(lambda: recorded(gap["sequence"]))
                    raw = journal.get("inbox", ident, required=True)
                    self.assertEqual(raw.data["observation"]["coverage"], "missing")
                    self.assertEqual(json.loads(raw.data["observation"]["content"])["kind"], "gap")
                    self.assertFalse(any(baseline < sequence < gap["sequence"] for sequence in captured))
                    self.assertEqual(bridge.cursor, gap["sequence"])
                    return dict(before=baseline, overflow_sequence=gap["sequence"], event_count=BURST,
                                retained=len(retained["events"]), overwritten=retained["events"][0]["seq"]-baseline-1,
                                missing_inbox=ident, missing_ref=raw.ref)

                with patch.object(gate.inbox, "receive", side_effect=observe_append), \
                        patch.object(bridge, "sample", side_effect=pause_sampling):
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        await until(caught_up)
                        pending = None
                        if mode != "idle":
                            pending = asyncio.create_task(host.step(thread))
                        try:
                            if pending:
                                await asyncio.wait_for(held.wait(), 12)
                            if mode == "overflow":
                                gap_record = await overflow()
                                evidence["gap"] = gap_record
                            rounds = 1 if mode == "overflow" else REFRESHES
                            samples = []
                            for _ in range(rounds):
                                samples.append(await background_refresh())
                            if pending:
                                self.assertFalse(pending.done())
                                self.assertEqual(len(wire), 1)
                        finally:
                            sampling_released.set()
                            release.set()
                            if pending:
                                prior = await pending
                                self.assertEqual((prior.code, prior.finish), (0, "local_final"), prior)
                        result = await host.step(thread)
                        self.assertEqual((result.code, result.finish), (0, "local_final"), result)
                        self.assertEqual(len(samples), rounds)
                        self.assertEqual(len({row["sequence"] for row in samples}), rounds)
                        last_packet, context = wire[-1]
                        self.assertIn(samples[-1]["inbox_id"], last_packet.manifest["shown"])
                        if mode == "overflow":
                            self.assertIn(gap_record["missing_inbox"], last_packet.manifest["shown"])
                            gap_wire, = [item for item in context["deltas"] if item.get("ref") == gap_record["missing_ref"]]
                            self.assertEqual(gap_wire["coverage"], "missing")
                    self.assertIsNone(bridge.fault)

            values = [row["device_to_inbox_ms"] for row in samples]
            evidence.update(samples=samples, missing_generated=len(samples)-len({x["sequence"] for x in samples}),
                            median_device_to_inbox_ms=median(values), max_device_to_inbox_ms=max(values),
                            model_calls=len(wire), cold_replay=True)
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(run, options={"workspace": True}, calls=5)
        if path := os.environ.get("PISCES_AE_E_SENSOR_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_idle_latency(self):
        self.measure("idle")

    def test_held_latency(self):
        self.measure("held")

    def test_overflow_reports_gap_then_recovers(self):
        self.measure("overflow")
