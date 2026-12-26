"""Pause a native PTY attempt with its real worker return held by the fixture."""
import asyncio
from contextlib import AsyncExitStack
import json
import sys
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider
from deep_fixture import HTTP, chat, profile
from test_desktop_integration import call, payload

from experiments.cd.native_ae_e import APP, MARKER, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from experiments.three_line_integration.native_sustained_desktop import presented_body
from pisces_h01 import budget
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import Journal, parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling

from .replay import write


def action(journal, row):
    event = journal.events[row.ref]
    data = row.data
    return dict(ref=row.ref, event=event["kind"], parents=parents(event, journal.detail(row.ref)),
                grant=event["grant"], epoch=event["epoch"], request=data["request"], state=data["state"],
                reason=data.get("reason"), attempts=data["attempts"], rc=data.get("rc"),
                operation_effects=data["effects"])


class DesktopReceiptOwnership(AsyncCase):
    def exercise(self, arm):
        result = {"arm": arm}
        control = self.control
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        async def run():
            loop = asyncio.get_running_loop()
            returned, released, finished = asyncio.Event(), Event(), asyncio.Event()
            dispatches = []
            input_ids = []
            schedule = Scheduling(image_cognition=True, image_recall=False, h02_dynamics=True, self_model=True)
            cfg = dict(profile=profile(calls=8), calls=8, duration=180_000, scheduling=schedule,
                       options=dict(workspace=True, common_attention=True, multi_reflections=True))

            def environment(journal=None):
                alternate = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 1,
                                             ("synthetic",), max_output=1024))
                return self.env(journal=journal, extra=(alternate,), **cfg)

            async def device(stack, name):
                root = self.home / name
                root.mkdir()
                receipt = root / "received"
                app = Application("target", (sys.executable, "-u", "-c", APP, str(root / "paint"), str(receipt)))
                client = await stack.enter_async_context(Client(root, [app]))
                window = await asyncio.to_thread(client.open, "target")

                async def ready():
                    state = await asyncio.to_thread(client.observe)
                    return "Fixture ready" in str(state["screen"]["rows"])

                await until(ready)
                return client, window, receipt

            def start_bridge(gate, client, focus):
                return DesktopBridge(gate, client, Permit(gate.grant.id, focus, ("target",)),
                                     guard=lambda: True, projector=view)

            async with AsyncExitStack() as stack:
                client, window, receipt = await device(stack, "original")
                native_input = client.input

                def delayed_input(**request):
                    dispatches.append(request["window"])
                    reply = native_input(**request)
                    loop.call_soon_threadsafe(returned.set)
                    if arm != "timely" and not released.wait(12):
                        raise TimeoutError("test worker release")
                    loop.call_soon_threadsafe(finished.set)
                    return reply

                async def respond(calls):
                    if len(calls) == 1:
                        return chat(tools=[call({"op": "observe"})])
                    if len(calls) == 2:
                        state = json.loads(payload(calls)["stdout"])
                        self.assertEqual(state["focus"], window)
                        tool = call(dict(op="input", text=MARKER, window=window, generation=state["generation"],
                                         focus_epoch=state["focus_epoch"], revision=state["screen"]["revision"]))
                        input_ids.append(tool["id"])
                        return chat(tools=[tool])
                    return chat("Recorded the local result.")

                async with environment() as (journal, focus, gate, provider):
                    bridge = start_bridge(gate, client, focus)
                    wire = HTTP(respond)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, wire)
                    result["old"] = old = dict(grant=journal.grant, epoch=journal.epoch,
                                              device_generation=bridge.generation, unknown=None)

                    async def input_row(state):
                        for ident, row in journal.items("action").items():
                            if row.data["call"] in input_ids and row.data["state"] == state:
                                return ident, row

                    with patch.object(client, "input", delayed_input):
                        async with Host(gate, self.native, desktop_bridge=bridge) as host:
                            self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                            step = asyncio.create_task(host.step(focus))
                            try:
                                await asyncio.wait_for(returned.wait(), 30)

                                async def independent_input():
                                    return receipt.is_file() and receipt.read_text() == MARKER

                                await until(independent_input)
                                if arm == "timely":
                                    await step
                                else:
                                    self.assertFalse(finished.is_set())
                                count = len(wire.calls)
                                await gate.control("pause")
                                if arm != "timely":
                                    _, uncertain = await until(lambda: input_row("unknown"))
                                    old["unknown"] = action(journal, uncertain)
                                    if arm == "late_same_owner":
                                        released.set()
                                await step
                                if wire.failure:
                                    raise wire.failure
                                state = "unknown" if arm == "late_after_close" else "finished"
                                ident, terminal = await until(lambda: input_row(state))
                                with self.assertRaises(Rejected):
                                    await host.step(focus)
                                old.update(terminal=action(journal, terminal), dispatches=len(dispatches),
                                           actual_input=receipt.read_text(), pending_models=bool(gate.ledger.pending()),
                                           fault_latched=bool(bridge.fault), post_pause_presentations=len(wire.calls)-count)
                            finally:
                                if arm != "late_after_close" or "terminal" not in old:
                                    released.set()
                    original_actions = journal.items("action")
                    old.update(paused=budget.snapshot(control.directory)["paused"],
                               reconciled=[ref for ref in journal.order if journal.events[ref]["kind"]=="action.reconciled"])
                old["replay"] = replay(control).checksum() == journal.checksum()
                (control.directory / budget.FILENAME).rename(control.directory / "original-budget.sqlite")
                replacement, _, replacement_receipt = await device(stack, "replacement")

                async with environment(Journal(control)) as (renewed, focus, gate, provider):
                    if arm == "late_after_close":
                        self.assertFalse(finished.is_set())
                        released.set()
                        await asyncio.wait_for(finished.wait(), 7)
                        old["receipt_released_after_close"] = True
                    restored = start_bridge(gate, replacement, focus)
                    claim = {}

                    async def observe(calls):
                        if len(calls) == 1:
                            claim.update(presented_body(gate, provider, calls)["claim"])
                            return chat(tools=[call({"op": "observe"})])
                        return chat("Observed the replacement.")

                    subsequent = HTTP(observe)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, subsequent)
                    denial = None
                    try:
                        async with Host(gate, self.native, desktop_bridge=restored) as host:
                            self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                            await host.step(focus)
                    except Rejected as error:
                        if arm != "late_after_close" or str(error) != "unknown_actions":
                            raise
                        denial = str(error)
                    if subsequent.failure:
                        raise subsequent.failure
                    current = renewed.items("action")
                    if denial is None:
                        self.assertEqual((claim["generation"], claim["permission_state"]),
                                         (restored.generation, "current_thread"))
                    cap = budget.snapshot(control.directory)
                    result["new"] = dict(grant=renewed.grant, epoch=renewed.epoch, denial=denial,
                                         actions=[action(renewed, row) for key, row in current.items() if key not in original_actions],
                                         new_generation=restored.generation, model_presentations=len(subsequent.calls),
                                         old_ref_on_wire=old["terminal"]["ref"] in canonical(subsequent.calls),
                                         old_action_preserved=current[ident] == original_actions[ident],
                                         active_budget=bool(cap and not cap["paused"]), old_input=receipt.read_text(),
                                         replacement_input=replacement_receipt.read_text() if replacement_receipt.exists() else "")
                    result["external_model_calls"] = sum(len(w.calls) for w in (wire, subsequent) if w.external)
                result["new"]["replay"] = replay(control).checksum() == renewed.checksum()

        enable_protocol()
        try:
            asyncio.run(asyncio.wait_for(run(), 95))
        finally:
            disable_protocol()
            write(result)

    def test_timely(self):
        self.exercise("timely")

    def test_late_same_owner(self):
        self.exercise("late_same_owner")

    def test_late_after_close(self):
        self.exercise("late_after_close")
