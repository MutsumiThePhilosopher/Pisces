"""Keep desktop sensing and a later task alive across an explicit native stop."""

import asyncio
import json
import os
from pathlib import Path
import sys

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call as sandbox_call, chat, profile
from test_desktop_integration import call, payload

from experiments.cd.native_ae_e import APP, MARKER, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import budget
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.threads import Threads


FOLLOWUP = "fresh-followup"


class DesktopStop(AsyncCase):
    def exercise(self, stopped):
        evidence = {"stopped": stopped}

        async def run():
            root = self.home / "stop-desktop"
            root.mkdir()
            names = ("target", "other")
            signals = {name: root / (name + ".signal") for name in names}
            receipts = {name: root / (name + ".received") for name in names}
            apps = [Application(name, (sys.executable, "-u", "-c", APP, str(signals[name]), str(receipts[name])))
                    for name in names]
            config = dict(profile=profile(calls=8), calls=8, rounds=3, options={"workspace": True})
            held, release = asyncio.Event(), asyncio.Event()
            original_view = {}

            def read_bytes(name):
                file = receipts[name]
                return file.read_text() if file.exists() else ""

            async def respond(calls, text, first=False):
                if len(calls) == 1:
                    return chat(tools=[call({"op": "observe"})])
                result = payload(calls)
                self.assertEqual(result["rc"], 0, result)
                if len(calls) == 2:
                    state = json.loads(result["stdout"])
                    self.assertIn("Fixture ready", str(state["screen"]["rows"]))
                    if first:
                        original_view.update(state)
                        held.set()
                        await asyncio.wait_for(release.wait(), 25)
                        evidence["first_reply_returned"] = True
                    return chat(tools=[call(dict(op="input", text=text, window=state["focus"],
                                                 generation=state["generation"], focus_epoch=state["focus_epoch"],
                                                 revision=state["screen"]["revision"]))])
                self.assertEqual(len(calls), 3)
                return chat(tools=[sandbox_call("sandbox_job", "FINAL='Verified the isolated input.'")])

            async def wire_first(calls):
                return await respond(calls, MARKER, first=True)

            async def wire_second(calls):
                return await respond(calls, FOLLOWUP)

            async with Client(root, apps) as desk:
                async def state():
                    return await asyncio.to_thread(desk.observe)

                async def ready():
                    return "Fixture ready" in str((await state())["screen"]["rows"])

                other = await asyncio.to_thread(desk.open, "other")
                await until(ready)
                target = await asyncio.to_thread(desk.open, "target")
                await until(ready)

                async def repaint(journal, thread, after):
                    signals["other"].touch()

                    async def observed():
                        for row in journal.items("inbox").values():
                            obs = row.data["observation"]
                            if obs["source"] == "desktop.sensor":
                                event = json.loads(obs["content"])
                                if event.get("window") == other and event["kind"] == "screen" and event["sequence"] > after:
                                    self.assertEqual(obs["threads"], [thread])
                                    return row.ref, event["sequence"]

                    return await until(observed)

                async def wait_bytes(value):
                    async def arrived():
                        return read_bytes("target") == value

                    await until(arrived)

                first = HTTP(wire_first)
                async with self.env(**config) as (journal, thread, gate, provider):
                    original_thread, original_workset = Threads(journal).get(thread)
                    evidence.update(first_epoch=journal.epoch, thread=thread)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, first)
                    bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, names),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        pending = asyncio.create_task(host.step(thread))
                        try:
                            await asyncio.wait_for(held.wait(), 22)
                            evidence["before_stop_sensor"], seq = await repaint(journal, thread, original_view["sequence"])
                            self.assertEqual(len(first.calls), 2)
                            self.assertFalse(pending.done())
                            self.assertIsNotNone(gate.active)
                            request = gate.active.e["request"]
                            if stopped:
                                await gate.control("stop", "monolith")
                                self.assertTrue(gate.controls.scoped_stopped("monolith"))
                                self.assertEqual(journal.get("unit", request, required=True).data["state"], "cancelling")
                            self.assertTrue(bridge.allowed())
                            evidence["after_control_sensor"], _ = await repaint(journal, thread, seq)
                            fresh = await state()
                            self.assertEqual((fresh["generation"], fresh["focus"], fresh["focus_epoch"], fresh["screen"]["revision"]),
                                             (original_view["generation"], target, original_view["focus_epoch"],
                                              original_view["screen"]["revision"]))
                            self.assertEqual(read_bytes("target"), "")
                        finally:
                            release.set()
                            first_slice = await pending

                        async def settled():
                            return not gate.ledger.pending()

                        await until(settled)
                        self.assertIsNone(bridge.fault)
                        if first.failure:
                            raise first.failure
                        self.assertTrue(evidence.get("first_reply_returned"))
                        self.assertEqual(len(first.calls), 2 if stopped else 3)
                        actions = [row for row in journal.items("action").values() if row.data.get("capability") == KIND]
                        self.assertEqual(len(actions), 1 if stopped else 2)
                        self.assertTrue(all((row.data["state"], row.data["attempts"]) == ("finished", 1) for row in actions))
                        if not stopped:
                            await wait_bytes(MARKER)
                        else:
                            self.assertEqual(read_bytes("target"), "")
                        self.assertEqual(read_bytes("other"), "")
                        unit = journal.get("unit", request, required=True)
                        evidence.update(first_state=unit.data["state"], first_request=request, first_unit=unit.ref,
                                        first_slice=first_slice.finish, first_actions=[row.ref for row in actions],
                                        first_wire_calls=len(first.calls), before_restart=read_bytes("target"))

                old_budget = budget.snapshot(self.control.directory)
                self.assertTrue(old_budget["paused"])
                self.assertEqual(old_budget["calls_used"], len(first.calls))
                budget_path = self.control.directory / budget.FILENAME
                budget_path.rename(budget_path.with_name("first-stopped-study-budget.sqlite"))

                second = HTTP(wire_second)
                async with self.env(journal=Journal(self.control), **config) as (restored, _, gate, provider):
                    self.assertGreater(restored.epoch, evidence["first_epoch"])
                    before, workset = Threads(restored).get(thread)
                    self.assertEqual(before.data["topic"], original_thread.data["topic"])
                    self.assertEqual(workset.data["material"]["open"], original_workset.data["material"]["open"])
                    old_actions = set(restored.items("action"))
                    gate.providers["deepseek"] = DeepSeek(provider.profile, second)
                    bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, names),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        followup = await host.step(thread)
                        self.assertEqual((followup.finish, followup.code, followup.errors), ("local_final", 0, []))
                        if second.failure:
                            raise second.failure
                        self.assertEqual(len(second.calls), 3)
                        expected = ("" if stopped else MARKER) + FOLLOWUP
                        await wait_bytes(expected)
                        self.assertEqual(read_bytes("other"), "")
                        self.assertIsNone(bridge.fault)
                        self.assertFalse(gate.ledger.pending())
                        current = restored.items("action")
                        new = [row for key, row in current.items() if key not in old_actions and row.data.get("capability") == KIND]
                        self.assertEqual(len(new), 2)
                        self.assertTrue(all((row.data["state"], row.data["attempts"]) == ("finished", 1) for row in new))
                        self.assertEqual(replay(self.control).checksum(), restored.checksum())
                        evidence.update(second_epoch=restored.epoch, second_wire_calls=len(second.calls),
                                        second_actions=[row.ref for row in new], cold_replay=True,
                                        after_restart=read_bytes("target"), other_bytes=read_bytes("other"))

        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        enable_protocol()
        try:
            asyncio.run(asyncio.wait_for(run(), 100))
        finally:
            disable_protocol()
        if path := os.environ.get("PISCES_AE_E_STOP_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_keeps_current_input(self):
        self.exercise(False)

    def test_stops_the_pending_input(self):
        self.exercise(True)
