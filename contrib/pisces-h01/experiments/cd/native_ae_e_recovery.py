"""A native desktop run, three local failure points, and a new owner epoch."""
import asyncio
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, chat, profile
from test_desktop_integration import call, payload

from experiments.cd.native_ae_e import APP, MARKER, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import budget
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition, needs_reconciliation
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek


class DesktopRecovery(AsyncCase):
    def exercise(self, mode):
        evidence = {"mode": mode}

        def archive_paused_budget(name):
            directory = self.control.directory
            snapshot = budget.snapshot(directory)
            self.assertTrue(snapshot["paused"])
            self.assertFalse(self.native.running)
            closed = directory / name
            self.assertFalse(closed.exists())
            (directory / budget.FILENAME).rename(closed)
            return snapshot["calls_used"]

        async def run():
            root = self.home / "recovery-desktop"
            root.mkdir()
            signal, received = root / "signal", root / "received"
            app = Application("target", (sys.executable, "-u", "-c", APP, str(signal), str(received)))
            cfg = dict(profile=profile(calls=8), calls=8, rounds=3, options={"workspace": True})
            requests, effects, lost = [], [], []

            def physical_input():
                return received.read_text() if received.exists() else ""

            async def tool_exchange(calls):
                if len(calls) == 1:
                    return chat(tools=[call({"op": "observe"})])
                raw = payload(calls)
                self.assertEqual(raw["rc"], 0)
                if len(calls) == 2:
                    observed = json.loads(raw["stdout"])
                    self.assertIn("Fixture ready", str(observed["screen"]["rows"]))
                    request = dict(op="input", text=MARKER, window=observed["focus"],
                                   revision=observed["screen"]["revision"], generation=observed["generation"],
                                   focus_epoch=observed["focus_epoch"])
                    requests.append(request)
                    return chat(tools=[call(request)])
                self.assertEqual(mode, "acknowledged")
                self.assertEqual(len(calls), 3)
                self.assertEqual(json.loads(raw["stdout"])["status"], "sent")
                return chat("The native tool returned its delivery result.")

            first = HTTP(tool_exchange)
            async with Client(root, [app]) as desk:
                await asyncio.to_thread(desk.open, "target")

                async def app_ready():
                    state = await asyncio.to_thread(desk.observe)
                    return "Fixture ready" in str(state["screen"]["rows"])

                await until(app_ready)
                dispatch = desk.input

                def input_once(**request):
                    effects.append(request)
                    if mode == "unconfirmed_before":
                        return {"status": "unknown"}
                    result = dispatch(**request)
                    if mode == "unconfirmed_after":
                        return {"status": "unknown"}
                    return result

                async with self.env(**cfg) as (journal, thread, gate, provider):
                    epoch = journal.epoch
                    gate.providers["deepseek"] = DeepSeek(provider.profile, first)
                    bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, ("target",)),
                                           guard=lambda: True, projector=view)
                    persist = journal.emit

                    def terminal_fault(kind, updates=(), *args, **kwargs):
                        if kind == "action.terminal" and effects and not lost:
                            entry, = updates
                            self.assertEqual(entry["data"]["state"], "finished")
                            self.assertEqual(entry["data"]["capability"], KIND)
                            lost.append(entry["id"])
                            raise OSError("synthetic terminal write failure")
                        return persist(kind, updates, *args, **kwargs)

                    write = (patch.object(journal, "emit", side_effect=terminal_fault)
                             if mode == "lost_terminal" else nullcontext())
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        cognition = Cognition(host)
                        host.authorize = cognition.authorize
                        with patch.object(desk, "input", side_effect=input_once), write:
                            await cognition.opportunity()
                            self.assertIsNotNone(cognition.foreground)
                            first_slice = await cognition.foreground
                            await cognition.finish()
                        if first.failure:
                            raise first.failure
                        self.assertEqual(len(requests), 1)
                        self.assertEqual(len(effects), 1)
                        self.assertEqual(effects[0]["text"], requests[0]["text"])
                        self.assertEqual(len(first.calls), 3 if mode == "acknowledged" else 2)
                        _, action_id = first_slice.jobs
                        action = journal.get("action", action_id, required=True)
                        state = {"acknowledged": "finished", "lost_terminal": "running"}.get(mode, "unknown")
                        self.assertEqual(action.data["state"], state)
                        self.assertEqual(action.data["attempts"], 1)
                        self.assertEqual(needs_reconciliation(journal), mode != "acknowledged")
                        if mode != "acknowledged":
                            self.assertEqual(cognition.stop_reason(), "reconciliation_required")
                        if mode == "lost_terminal":
                            self.assertEqual(lost, [action_id])
                        expected = "" if mode == "unconfirmed_before" else MARKER
                        if expected:
                            async def input_read_back():
                                return physical_input() == expected

                            await until(input_read_back)
                        self.assertEqual(physical_input(), expected)
                        evidence.update(old_epoch=epoch, original_action=action.ref,
                                        original_state=state, original_reason=action.data.get("reason"),
                                        scheduler_stop=cognition.stop_reason(), first_wire_calls=len(first.calls),
                                        first_dispatches=len(effects), before_restart=physical_input())

                # Match the local checkpoint restore rule for a fresh grant.
                # Retain the paused mirror, including its first-turn charges.
                evidence["old_mirror_calls"] = archive_paused_budget("closed-initial-budget.sqlite")
                self.assertEqual(evidence["old_mirror_calls"], len(first.calls))

                async def read_only(calls):
                    if len(calls) == 1:
                        return chat(tools=[call({"op": "observe"})])
                    self.assertEqual(len(calls), 2)
                    observed = json.loads(payload(calls)["stdout"])
                    self.assertIn("Fixture ready", str(observed["screen"]["rows"]))
                    return chat("Observed the existing desktop.")

                second = HTTP(read_only)
                async with self.env(journal=Journal(self.control), **cfg) as (restored, thread, gate, provider):
                    self.assertGreater(restored.epoch, epoch)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, second)
                    bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, ("target",)),
                                           guard=lambda: True, projector=view)
                    count = len(restored.items("action"))
                    old_inbox = restored.items("inbox")

                    async def next_screen():
                        for ident, row in restored.items("inbox").items():
                            item = row.data["observation"]
                            if ident not in old_inbox and item["source"] == "desktop.sensor":
                                self.assertEqual(item["threads"], [thread])
                                self.assertEqual(json.loads(item["content"])["kind"], "screen")
                                return row.ref

                    admitted = gate.inbox.receive
                    sensor_errors = []

                    async def capture_sensor_error(observation):
                        try:
                            return await admitted(observation)
                        except Rejected as error:
                            sensor_errors.append(str(error))
                            raise

                    with patch.object(desk, "input", side_effect=input_once):
                        if mode == "acknowledged":
                            with patch.object(gate.inbox, "receive", side_effect=capture_sensor_error):
                                async with Host(gate, self.native, desktop_bridge=bridge) as host:
                                    followup = await host.step(thread)
                                    self.assertEqual(sensor_errors, [], bridge.fault)
                                    signal.touch()
                                    evidence["restart_screen"] = await until(next_screen)
                            if second.failure:
                                raise second.failure
                            job, = followup.jobs
                            read = restored.get("action", job, required=True)
                            self.assertEqual((read.data["state"], read.data.get("rc")), ("finished", 0),
                                             (followup, read.data, len(second.calls)))
                            self.assertEqual(len(restored.items("action")), count + 1)
                            self.assertEqual(len(second.calls), 2, followup)
                            for ident, old in old_inbox.items():
                                self.assertEqual(restored.get("inbox", ident), old)
                            evidence.update(restart_observation=read.ref, restart_exit_code=followup.code,
                                            restart_finish=followup.finish, restart_errors=followup.errors)
                        else:
                            for attempt in range(2):
                                with self.assertRaisesRegex(Rejected, "^unknown_actions$"):
                                    async with Host(gate, self.native, desktop_bridge=bridge):
                                        self.fail("Restart admitted an unresolved action")
                                # The native host prepares a new cap before
                                # checking Broker recovery. Keep each rejected
                                # cap and confirm no provider charge hit it.
                                budget.pause(self.control.directory)
                                used = archive_paused_budget(f"closed-denied-budget-{attempt}.sqlite")
                                self.assertEqual(used, 0)
                            self.assertFalse(second.calls)
                            self.assertEqual(len(restored.items("action")), count)
                    if second.failure:
                        raise second.failure
                    recovered = restored.get("action", action_id, required=True)
                    self.assertEqual(recovered.data["state"], "finished" if mode == "acknowledged" else "unknown")
                    self.assertEqual(recovered.data["attempts"], 1)
                    if mode == "lost_terminal":
                        self.assertEqual(recovered.data["reason"], "unconfirmed_worker")
                        self.assertIn(action.ref, restored.events[recovered.ref]["refs"])
                    else:
                        self.assertEqual(recovered.ref, action.ref)
                    self.assertEqual(replay(self.control).checksum(), restored.checksum())
                    evidence.update(new_epoch=restored.epoch, recovered_action=recovered.ref,
                                    recovered_state=recovered.data["state"], recovered_reason=recovered.data.get("reason"),
                                    second_wire_calls=len(second.calls), cold_replay=True,
                                    restart_denials=0 if mode == "acknowledged" else 2)
                self.assertEqual(len(effects), 1)
            self.assertEqual(physical_input(), expected)
            evidence["after_restart"] = physical_input()

        enable_protocol()
        try:
            asyncio.run(asyncio.wait_for(run(), 100))
        finally:
            disable_protocol()
        if path := os.environ.get("PISCES_AE_E_RECOVERY_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_acknowledged(self):
        self.exercise("acknowledged")

    def test_unconfirmed_before(self):
        self.exercise("unconfirmed_before")

    def test_unconfirmed_after(self):
        self.exercise("unconfirmed_after")

    def test_lost_terminal(self):
        self.exercise("lost_terminal")
