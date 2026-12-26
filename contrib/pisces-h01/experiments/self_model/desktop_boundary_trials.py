"""Observe self-model scope from the real desktop and native action paths."""
import asyncio
from contextlib import AsyncExitStack
import os
from pathlib import Path
import sys

from continuity_fixture import AsyncCase, Provider
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import events
from pisces_h01.codec import canonical, millis, Rejected
from pisces_h01.continuity.desktop_bridge import DesktopBridge, Permit
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash


def record(case, **measurements):
    path = Path(os.environ["PISCES_DESKTOP_BOUNDARY_TRACE"])
    with path.open("a", encoding="utf-8") as tape:
        tape.write(canonical(dict(case=case, **measurements)) + "\n")


class DesktopBoundary(AsyncCase):
    def test_observed_scope_and_local_survivor(self):
        self.clock.t = millis()
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        async def run(j, thread, gate, offline):
            other = Threads(j).open("Independent work", delta={"note": "No desktop permit."})
            guard = {"allowed": True}
            app = Application("screen", (sys.executable, "-u", "-c",
                                          "import time; print('Boundary fixture'); time.sleep(25)"))

            async def make_device(stack, name, allowed):
                directory = self.home / name
                directory.mkdir()
                device = await stack.enter_async_context(Client(directory, [app]))
                await asyncio.to_thread(device.open, "screen")
                async with asyncio.timeout(5):
                    while "Boundary fixture" not in canonical((await asyncio.to_thread(device.observe))["screen"]):
                        await asyncio.sleep(.02)
                bridge = DesktopBridge(gate, device, Permit(gate.grant.id, thread, ("screen",)),
                                       guard=allowed, projector=view, interval=5)
                return device, bridge

            async def tick():
                self.clock.advance(15)
                self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))

            def snapshot(case, tid, **extra):
                data, _ = present(gate, tid, ("synthetic",), include_self=True)
                self_view = data.get("self_snapshot", {})
                profile = self_view.get("instruments", {}).get("desktop", {})
                record(case, desktop_available=profile.get("available"),
                       desktop_attachment=profile.get("attachment"),
                       desktop_authorization=profile.get("permission_state"),
                       ownership=profile.get("ownership"), membership=profile.get("membership"),
                       control=profile.get("control"), scope=data["scope"],
                       self_generation=profile.get("generation"),
                       h02=data["source"], thread=tid, **extra)

            async with AsyncExitStack() as stack:
                device, bridge = await make_device(stack, "original", lambda: guard["allowed"])
                async with Host(gate, self.native, desktop_bridge=bridge) as host:
                    await tick()
                    initial = await asyncio.to_thread(device.observe)
                    snapshot("permitted_thread", thread, generation=initial["generation"])
                    snapshot("other_thread", other, generation=initial["generation"])
                    guard["allowed"] = False
                    historic, _ = present(gate, thread, ("synthetic",), include_self=True)
                    stale_view = historic.get("self_snapshot", {}).get("instruments", {}).get("desktop", {})
                    record("revoked_before_sample", shows_stale_available=stale_view.get("available") is True,
                           has_h02=bool(historic), h02=historic["source"])
                    await tick()
                    snapshot("revoked", thread)

                    unit = dict(grant=gate.grant.id, thread=thread, role="monolith",
                                manifest={"domains": ["synthetic"]})
                    denied = await bridge.dispatch(unit, canonical(dict(op="open", app="screen",
                                                  generation=initial["generation"], focus_epoch=initial["focus_epoch"])),
                                                   check=lambda _: self.fail("revoked dispatch reached the device"))
                    after = await asyncio.to_thread(device.observe)
                    optical_change = initial["windows"] != after["windows"]
                    guard["allowed"] = True
                    await tick()
                    snapshot("operator_guard_reset", thread)

                    async def respond(_packet, _activity, _wire):
                        return bash("printf '%s' '{\"status\":\"continued\"}' > "
                                    + str((area/"continued.json").relative_to(self.native.work)) + "\nFINAL=done")

                    offline.respond = respond
                    finished = await host.step(other)
                    self.assertEqual(finished.finish, "local_final")
                    job, = finished.jobs
                    local = j.get("action", job, required=True)
                    with self.open() as runtime:
                        rb = runtime.probe("continued.json", "status")
                        sealed = events.verify(self.control, runtime.store.adapter.original(runtime.db, rb))
                    record("readback", revoked_desktop_unchanged=not optical_change,
                           revoked_dispatch_code=denied["rc"], file_readback=sealed["payload"]["detail"]["value"],
                           local_actions=len(j.items("action")), local_attempts=local.data["attempts"],
                           journal_replay=replay(self.control).checksum() == j.checksum(), action=local.ref,
                           file_ref=rb, offline_calls=len(offline.calls))

                    await bridge.stop()
                    disconnected, next_bridge = await make_device(stack, "disconnect", lambda: True)
                    host.desktop_bridge = next_bridge
                    await asyncio.to_thread(disconnected._rpc, "shutdown")
                    await asyncio.to_thread(disconnected.proc.wait, 3)
                    await next_bridge.sample()
                    await tick()
                    snapshot("device_disconnected", thread, fault=next_bridge.fault)

                    await next_bridge.stop()
                    replacement, replacement_bridge = await make_device(stack, "replacement", lambda: True)
                    host.desktop_bridge = replacement_bridge
                    replacement_bridge.start()
                    await tick()
                    restored = await asyncio.to_thread(replacement.observe)
                    self.assertNotEqual(restored["generation"], initial["generation"])
                    snapshot("replacement", thread, generation=restored["generation"])

                    current = j.get("cursor", gate.dynamics.id).ref
                    calls, actions = len(offline.calls), len(j.items("action"))
                    gate.controls.stop("pause")
                    self.assertIsNone(await asyncio.to_thread(gate.dynamics.tick))
                    with self.assertRaises(Rejected):
                        await host.step(other)
                    record("normal_pause", no_new_h02=j.get("cursor", gate.dynamics.id).ref == current,
                           no_new_calls=len(offline.calls) == calls, no_new_actions=len(j.items("action")) == actions)

        monotonic = lambda: self.clock() / 1000
        secondary = Provider(Backend("deepseek", "deepseek-flash", "text", 4, ("synthetic",), max_output=1024))
        self.drive(run, journal=Journal(self.control, clock=self.clock, monotonic=monotonic), calls=8,
                   clock=dict(now=self.clock, monotonic=monotonic), duration=180000, extra=(secondary,),
                   receive=1024, scheduling=Scheduling(image_cognition=True, image_recall=False,
                                                       h02_dynamics=True, self_model=True),
                   options=dict(workspace=True, common_attention=True, multi_reflections=True))
