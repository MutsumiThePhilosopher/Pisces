"""Run concurrent desktop perception and competing Inbox work through the owner."""
import asyncio
import json
import os
from pathlib import Path
import sys

from continuity_fixture import AsyncCase, message
from deep_fixture import HTTP, chat, profile
from test_desktop_integration import call, payload

from experiments.cd.native_ae_e import APP, MARKER, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import budget
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class SustainedDesktop(AsyncCase):
    def exercise(self, revoke):
        evidence = {"revoke": revoke}

        async def run():
            folder = self.home / "continuous-desktop"
            folder.mkdir()
            signals = {name: folder / f"{name}.signal" for name in ("target", "other")}
            receipts = {name: folder / f"{name}.received" for name in signals}
            apps = [Application(name, (sys.executable, "-u", "-c", APP, str(signals[name]), str(receipts[name])))
                    for name in signals]
            cfg = dict(profile=profile(calls=12), calls=12, rounds=3, duration=600_000,
                       options={"workspace": True}, rest_ms=0,
                       scheduling=Scheduling(exploration=False, listen_when_idle=True))
            async with Client(folder, apps) as device:
                async def screen_ready():
                    state = await asyncio.to_thread(device.observe)
                    return "Fixture ready" in str(state["screen"]["rows"])

                other = await asyncio.to_thread(device.open, "other")
                await until(screen_ready)
                target = await asyncio.to_thread(device.open, "target")
                await until(screen_ready)

                async with self.env(**cfg) as (journal, thread, gate, provider):
                    threads = Threads(journal)
                    epoch = journal.epoch
                    candidates = [threads.open(topic) for topic in ("Read the gauge", "Review a note")]
                    for candidate in candidates:
                        threads.transition(candidate, 1, "dormant", "awaiting_input")
                    held, release = asyncio.Event(), asyncio.Event()
                    device_permitted = True
                    observed = {}
                    tool_result = {}

                    async def respond(calls):
                        turn = len(calls)
                        if turn == 1:
                            return chat(tools=[call({"op": "observe"})])
                        if turn == 2:
                            observed.update(json.loads(payload(calls)["stdout"]))
                            self.assertEqual(observed["focus"], target)
                            held.set()
                            await asyncio.wait_for(release.wait(), 20)
                            return chat(tools=[call(dict(op="input", text=MARKER, window=observed["focus"],
                                                         generation=observed["generation"],
                                                         focus_epoch=observed["focus_epoch"],
                                                         revision=observed["screen"]["revision"]))])
                        if turn == 3:
                            tool_result.update(payload(calls))
                        return chat("The fixture returned an observation.")

                    wire = HTTP(respond)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, wire)
                    bridge = DesktopBridge(gate, device, Permit(gate.grant.id, thread, tuple(signals)),
                                           guard=lambda: device_permitted, projector=view)

                    async def receive():
                        nonlocal device_permitted
                        await asyncio.wait_for(held.wait(), 25)
                        try:
                            signals["other"].touch()

                            async def repaint():
                                for row in journal.items("inbox").values():
                                    sample = row.data["observation"]
                                    if sample["source"] != "desktop.sensor":
                                        continue
                                    event = json.loads(sample["content"])
                                    if (event.get("window") == other and event["kind"] == "screen"
                                            and event["sequence"] > observed["sequence"]):
                                        return row.ref

                            evidence["desktop_during_model"] = await until(repaint)
                            self.assertEqual(len(wire.calls), 2)
                            stimuli = [message(candidate, index, f"Independent reading {index}")
                                       for index, candidate in enumerate(candidates)]
                            await asyncio.gather(*(gate.inbox.receive(row) for row in stimuli))

                            async def both_ready():
                                return all(threads.get(candidate)[0].data["state"] == "runnable"
                                           for candidate in candidates)

                            await until(both_ready)
                            evidence["competing_inputs"] = [journal.get("inbox", row.id).ref for row in stimuli]
                            if revoke:
                                device_permitted = False
                                self.assertFalse(bridge.allowed())
                            self.assertFalse(any(path.exists() for path in receipts.values()))
                        finally:
                            release.set()

                    async def archive(stretch, _ended):
                        current, _ = threads.get(stretch.thread)
                        threads.transition(stretch.thread, current.version, "archived", "fixture_finished")

                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        status, _ = await asyncio.gather(Cognition(host, displayed=archive).run(), receive())
                    if wire.failure:
                        raise wire.failure
                    self.assertEqual((status["phase"], status["ended"]), ("rounds", 3), status)
                    self.assertEqual(status["failures"], [])
                    self.assertEqual(tool_result["rc"], 125 if revoke else 0)
                    decisions = []
                    for ref, event in journal.events.items():
                        if event["kind"] == "focus.arbitration":
                            decisions.append((ref, journal.detail(ref)["facts"]["decision"]))
                    contest, = [(ref, decision) for ref, decision in decisions
                                if set(decision["admitted"]) == set(candidates)]
                    evidence["contest"] = {"ref": contest[0], **contest[1]}
                    self.assertEqual({decision["winner"] for _, decision in decisions}, {thread, *candidates})
                    desktop_actions = [row for row in journal.items("action").values()
                                       if row.data.get("capability") == KIND]
                    self.assertCountEqual([row.data["state"] for row in desktop_actions],
                                          ["finished", "failed" if revoke else "finished"])
                    self.assertTrue(all(row.data["attempts"] == 1 for row in desktop_actions))
                    self.assertFalse(gate.ledger.pending())
                    evidence["desktop_actions"] = [row.ref for row in desktop_actions]
                    if not revoke:
                        async def delivered():
                            return receipts["target"].is_file() and receipts["target"].read_text() == MARKER

                        await until(delivered)
                    actual = receipts["target"].read_text() if receipts["target"].is_file() else ""
                    self.assertEqual(actual, "" if revoke else MARKER)
                    self.assertFalse(receipts["other"].exists())
                    evidence["target_readback"] = actual

                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                self.assertTrue(budget.snapshot(self.control.directory)["paused"])
                (self.control.directory / budget.FILENAME).rename(self.control.directory / "initial-budget.sqlite")
                async with self.env(journal=Journal(self.control), **{**cfg, "rounds": 1}) as (
                    restarted, focus, gate, provider
                ):
                    self.assertGreater(restarted.epoch, epoch)
                    before_inbox = restarted.items("inbox")

                    async def fresh_screen():
                        for ident, row in restarted.items("inbox").items():
                            sample = row.data["observation"]
                            if (ident not in before_inbox and sample["source"] == "desktop.sensor"
                                    and sample["threads"] == [focus]):
                                event = json.loads(sample["content"])
                                if event["kind"] == "screen" and event["window"] == target:
                                    return row.ref

                    async def read_existing(calls):
                        if len(calls) == 1:
                            signals["target"].touch()
                            evidence["restart_screen"] = await until(fresh_screen)
                            return chat(tools=[call({"op": "observe"})])
                        return chat("Observed existing desktop.")

                    read_only = HTTP(read_existing)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, read_only)
                    before = restarted.items("action")
                    bridge = DesktopBridge(gate, device, Permit(gate.grant.id, focus, tuple(signals)),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        status = await Cognition(host).run()
                    if read_only.failure:
                        raise read_only.failure
                    self.assertEqual((status["phase"], status["ended"]), ("rounds", 1))
                    latest = restarted.items("action")
                    self.assertTrue(all(latest[key] == value for key, value in before.items()))
                    new_action, = [row for key, row in latest.items() if key not in before]
                    self.assertEqual((new_action.data["state"], new_action.data["capability"]), ("finished", KIND))
                    self.assertEqual(receipts["target"].read_text() if receipts["target"].is_file() else "", actual)
                    evidence["restart"] = {"epoch": restarted.epoch, "observe": new_action.ref}
                self.assertEqual(replay(self.control).checksum(), restarted.checksum())

        enable_protocol()
        try:
            asyncio.run(asyncio.wait_for(run(), 100))
            evidence["passed"] = True
        finally:
            disable_protocol()
            if path := os.environ.get("PISCES_SUSTAINED_DESKTOP_TRACE"):
                with Path(path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_background_repaint_competing_input_effect_and_restart(self):
        self.exercise(False)

    def test_desktop_revocation_blocks_effect_and_preserves_other_work(self):
        self.exercise(True)
