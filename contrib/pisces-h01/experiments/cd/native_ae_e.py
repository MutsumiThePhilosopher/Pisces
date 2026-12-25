"""Paired delayed desktop input through the native provider, Inbox and Broker."""
import asyncio
import json
import os
from pathlib import Path
import sys

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, chat, profile
from test_desktop_integration import call, payload

from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek


MARKER = "paired-input"
REDRAW = "Independent synthetic repaint"
APP = """
import os, select, sys, tty
from pathlib import Path

signal, receipt = map(Path, sys.argv[1:])
tty.setcbreak(0)
print('Fixture ready', flush=True)
while True:
    if signal.exists():
        signal.unlink()
        print('Independent synthetic repaint', flush=True)
    if select.select([0], [], [], .02)[0]:
        data = os.read(0, 1024)
        if not data:
            break
        with receipt.open('ab') as output:
            output.write(data)
"""


async def until(probe, timeout=6):
    async with asyncio.timeout(timeout):
        while True:
            result = await probe()
            if result:
                return result
            await asyncio.sleep(.03)


class DelayedDesktop(AsyncCase):
    def exercise(self, cause, changed):
        evidence = {"cause": cause, "changed": changed}

        async def run(journal, thread, gate, provider):
            root = self.home / "desktop"
            root.mkdir()
            signals = {name: root / f"{name}.signal" for name in ("target", "other")}
            receipts = {name: root / f"{name}.received" for name in signals}
            apps = [Application(name, (sys.executable, "-u", "-c", APP, str(signals[name]), str(receipts[name])))
                    for name in signals]
            held, release = asyncio.Event(), asyncio.Event()
            live = True
            observed = {}
            tool_result = {}

            async def respond(calls):
                if len(calls) == 1:
                    return chat(tools=[call({"op": "observe"})])
                result = payload(calls)
                if len(calls) == 2:
                    self.assertEqual(result["rc"], 0)
                    observed.update(json.loads(result["stdout"]))
                    self.assertIn("Fixture ready", str(observed["screen"]["rows"]))
                    held.set()
                    await asyncio.wait_for(release.wait(), 25)
                    return chat(tools=[call(dict(op="input", text=MARKER, window=observed["focus"],
                                                 generation=observed["generation"],
                                                 focus_epoch=observed["focus_epoch"],
                                                 revision=observed["screen"]["revision"]))])
                self.assertEqual(len(calls), 3)
                tool_result.update(result)
                return chat("The fixture returned a tool result.")

            http = HTTP(respond)
            gate.providers["deepseek"] = DeepSeek(provider.profile, http)
            async with Client(root, apps) as desk:
                async def state():
                    return await asyncio.to_thread(desk.observe)

                async def ready():
                    screen = (await state())["screen"]
                    return "Fixture ready" in str(screen["rows"])

                other = await asyncio.to_thread(desk.open, "other")
                await until(ready)
                target = await asyncio.to_thread(desk.open, "target")
                await until(ready)
                bridge = DesktopBridge(gate, desk, Permit(gate.grant.id, thread, tuple(signals)),
                                       guard=lambda: live, projector=view)

                async def received_background():
                    for row in journal.items("inbox").values():
                        source = row.data["observation"]
                        if source["source"] != "desktop.sensor":
                            continue
                        event = json.loads(source["content"])
                        if (event.get("window") == other and event["kind"] == "screen"
                                and event["sequence"] > observed["sequence"]):
                            self.assertEqual(source["threads"], [thread])
                            self.assertNotIn(REDRAW, source["content"])
                            return row.ref

                async def target_redrawn():
                    return REDRAW in str((await state())["screen"]["rows"])

                async with Host(gate, self.native, desktop_bridge=bridge) as host:
                    pending = asyncio.create_task(host.step(thread))
                    try:
                        await asyncio.wait_for(held.wait(), 22)
                        self.assertEqual(observed["focus"], target)
                        signals["other"].touch()
                        evidence["background_ref"] = await until(received_background)
                        self.assertFalse(pending.done())
                        self.assertEqual(len(http.calls), 2)
                        evidence["inbox_while_wire_held"] = True
                        if changed and cause == "focus":
                            await asyncio.to_thread(desk.switch, other)
                            self.assertEqual((await state())["focus"], other)
                        if changed and cause == "screen":
                            signals["target"].touch()
                            await until(target_redrawn)
                            self.assertGreater((await state())["screen"]["revision"], observed["screen"]["revision"])
                        if changed and cause == "closed":
                            await asyncio.to_thread(desk.close_window, target)
                            self.assertNotIn(target, [window["window"] for window in (await state())["windows"]])
                        if changed and cause == "revoked":
                            live = False
                            self.assertFalse(bridge.allowed())
                        if not changed:
                            current = await state()
                            self.assertEqual(current["focus_epoch"], observed["focus_epoch"])
                            self.assertEqual(current["screen"]["revision"], observed["screen"]["revision"])
                        self.assertFalse(any(file.exists() for file in receipts.values()))
                    finally:
                        release.set()
                        await pending
                    if http.failure:
                        raise http.failure
                    self.assertEqual(len(http.calls), 3)
                    self.assertEqual(tool_result.get("rc"), 125 if changed else 0)
                    actions = [row for row in journal.items("action").values()
                               if row.data.get("capability") == KIND]
                    self.assertCountEqual([row.data["state"] for row in actions],
                                          ["finished", "failed" if changed else "finished"])
                    self.assertTrue(all(row.data["attempts"] == 1 for row in actions))
                    self.assertFalse(gate.ledger.pending())
                    if not changed:
                        async def marker_received():
                            file = receipts["target"]
                            return file.is_file() and file.read_bytes() == MARKER.encode()

                        await until(marker_received)
                self.assertIsNone(bridge.fault)

            actual = {name: file.read_text() if file.exists() else "" for name, file in receipts.items()}
            self.assertEqual(actual, {"target": "" if changed else MARKER, "other": ""})
            cold = replay(self.control)
            for row in actions:
                self.assertIn(row.ref, cold.events)
            self.assertIn(evidence["background_ref"], cold.events)
            evidence.update(tool_rc=tool_result["rc"], tool_error=tool_result["stderr"], actual=actual,
                            action_refs=[row.ref for row in actions], cold_replay=True, wire_calls=len(http.calls))

        enable_protocol()
        try:
            self.drive(run, profile=profile(calls=8), calls=8, options={"workspace": True})
        finally:
            disable_protocol()
            if path := os.environ.get("PISCES_AE_E_EVIDENCE"):
                with Path(path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_focus_control(self):
        self.exercise("focus", False)

    def test_focus_changed(self):
        self.exercise("focus", True)

    def test_screen_control(self):
        self.exercise("screen", False)

    def test_screen_changed(self):
        self.exercise("screen", True)

    def test_closed_control(self):
        self.exercise("closed", False)

    def test_closed_changed(self):
        self.exercise("closed", True)

    def test_revoked_control(self):
        self.exercise("revoked", False)

    def test_revoked_changed(self):
        self.exercise("revoked", True)
