"""Test desktop-only changes around the real native presentation boundary."""
import asyncio
from contextlib import AsyncExitStack
import sys
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider
from test_managed_native import bash
from test_workspace import continuity

from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import budget, events, soma
from pisces_h01.adapter import Adapter
from pisces_h01.codec import Rejected, millis
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.desktop_bridge import DesktopBridge, Permit
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.runtime import reading

from .replay import write


class DesktopPresentationTrials(AsyncCase):
    def trial(self, arm):
        self.clock.t = millis()
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        artifact = area / "check.json"
        relative = artifact.relative_to(self.native.work)

        async def run(journal, thread, gate, offline):
            guard = {"allowed": True}
            app = Application("screen", (sys.executable, "-u", "-c",
                                          "import time; print('Synthetic display'); time.sleep(25)"))

            async def device(stack, name, allowed):
                directory = self.home / name
                directory.mkdir()
                client = await stack.enter_async_context(Client(directory, [app]))
                await asyncio.to_thread(client.open, "screen")
                return DesktopBridge(gate, client, Permit(gate.grant.id, thread, ("screen",)),
                                     guard=allowed, projector=view, interval=5)

            providers = tuple(gate.providers.values())
            carried = []
            checked = []
            mirror_errors = []

            def capability(h02):
                snapshot = h02.get("self_snapshot", {})
                instruments = snapshot.get("instruments", {})
                return dict(source=h02.get("source"), desktop=instruments.get("desktop"),
                            shell=instruments.get("local_shell"), authority=snapshot.get("authority"),
                            identity=snapshot.get("continuity"),
                            storage=snapshot.get("resource_readings", {}).get("free_bytes"))

            def claim(packet):
                wire = packet.validate(gate.grant.backends[packet.envelope["provider"]])
                return dict(request=packet.envelope["request"], **capability(continuity(wire).get("h02_state", {})))

            def active_sample():
                owner = [journal.boot, journal.epoch, journal.grant]
                with reading(self.control) as db:
                    ref = soma.latest(db)["id"]
                    event = events.verify(self.control, Adapter(self.control).original(db, ref))
                self.assertEqual((event["producer"], event["kind"], event["mode"]),
                                 ("observer", "h01.soma.sampled", "actual"))
                self.assertFalse(event["payload"]["simulated"])
                observed = event["payload"]["readings"].get("sample_owner", {}).get("value")
                return dict(ref=ref, owner_matches=observed == owner)

            samples_at_delivery = []

            async def respond(packet, _activity, _wire):
                carried.append(claim(packet))
                samples_at_delivery.append(active_sample())
                if arm == "revoked_after_present":
                    guard["allowed"] = False
                return bash(f"printf '%s' '{{\"status\":\"recorded\"}}' > {relative}\nFINAL='Completed local check.'")

            for provider in providers:
                provider.respond = respond
            grant = gate.grant.fingerprint
            async with AsyncExitStack() as stack:
                old = await device(stack, "first-desktop", lambda: guard["allowed"])
                new = await device(stack, "second-desktop", lambda: True) if arm == "replacement_before_send" else None
                async with Host(gate, self.native, desktop_bridge=old) as host:
                    self.clock.advance(15)
                    with self.open() as runtime:
                        sample = soma.sample(runtime, force=True, owner=(journal.boot, journal.epoch, journal.grant))
                    self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                    before, _ = present(gate, thread, {"synthetic"}, include_self=True)
                    initial_view = capability(before)
                    initial = before["self_snapshot"]["instruments"]["desktop"]
                    initial_cursor = journal.get("cursor", gate.dynamics.id, required=True)
                    model = initial_cursor.data["self_model"]
                    self.assertEqual(model["metrics"]["free_bytes"]["source"], sample)
                    reserve = budget.reserve_packet

                    def mirrored(directory, controls, packet):
                        try:
                            ticket = reserve(directory, controls, packet)
                            checked.append(claim(packet))
                        except (AttributeError, KeyError, Rejected, TypeError, ValueError) as error:
                            mirror_errors.append((type(error).__name__, str(error)))
                            raise
                        if len(checked) == 1 and arm == "revoked_before_send":
                            guard["allowed"] = False
                        if len(checked) == 1 and new is not None:
                            host.desktop_bridge = new
                        return ticket

                    with patch.object(budget, "reserve_packet", mirrored):
                        stretch = await host.step(thread)
                        self.assertTrue(checked, (stretch.finish, stretch.errors, mirror_errors))
                        request = checked[0]["request"]
                        unit = journal.get("unit", request, required=True).data
                        receipt = unit["receipt"]
                        first = dict(state=unit["state"], presented=bool(unit.get("presented")),
                                     transported=len(carried), pending=bool(gate.ledger.pending()),
                                     actions=len(journal.items("action")), accounting=unit["accounting"],
                                     reason=receipt.get("reason"), remote_calls=receipt.get("calls"))
                        fresh_view, _ = present(gate, thread, {"synthetic"}, include_self=True) or ({}, None)
                        fresh_claim = fresh_view.get("self_snapshot", {}).get("instruments", {}).get("desktop")
                        fresh_state = capability(fresh_view)
                        recovery = None
                        if first["transported"] == 0:
                            again = await host.step(thread)
                            recovery = dict(finish=again.finish, errors=again.errors,
                                            units=[journal.get("unit", ident, required=True).data["state"] for ident in again.units])
                    sampled = None
                    if new is not None:
                        await old.stop()
                        new.start()
                        self.clock.advance(15)
                        sampled = bool(await asyncio.to_thread(gate.dynamics.tick))
                    cursor = journal.get("cursor", gate.dynamics.id, required=True)
                    latest = cursor.data.get("self_model", {}).get("actions", {}).get("desktop")
                    with self.open() as runtime:
                        ref = runtime.probe("check.json", "status")
                        record = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    calls = len(carried)
                    await gate.control("pause")
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    actions = [dict(state=row.data["state"], attempts=row.data["attempts"],
                                    publication=verified_publication(row.data)) for row in journal.items("action").values()]
                    write(dict(arm=arm, original=initial, checked=checked, carried=carried, first=first,
                               fresh_claim=fresh_claim, latest_claim=latest, new_generation=new.generation if new else None,
                               initial_view=initial_view, fresh_state=fresh_state, initial_sample=sample,
                               samples_at_delivery=samples_at_delivery,
                               replacement_cursor=cursor.ref,
                               sampled_replacement=sampled, retry=recovery, reconciliation=needs_reconciliation(journal),
                               actions=actions, readback=dict(producer=record["producer"], mode=record["mode"],
                                                              value=record["payload"]["detail"].get("value")),
                               same_grant=grant==gate.grant.fingerprint,
                               pending=bool(gate.ledger.pending()), no_post_stop=len(carried)==calls,
                               external_model_calls=sum(len(p.calls) for p in providers if p.external),
                               replay=replay(self.control).checksum()==journal.checksum()))

        monotonic = lambda: self.clock() / 1000
        alternate = Provider(Backend("deepseek", "deepseek-flash", "text", 4, ("synthetic",), max_output=1024))
        self.drive(run, journal=Journal(self.control, clock=self.clock, monotonic=monotonic), calls=8,
                   clock=dict(now=self.clock, monotonic=monotonic), duration=180000, extra=(alternate,),
                   receive=1024, scheduling=Scheduling(image_cognition=True, image_recall=False,
                                                       h02_dynamics=True, self_model=True),
                   options=dict(workspace=True, common_attention=True, multi_reflections=True))

    def test_unchanged(self):
        self.trial("unchanged")

    def test_revoked_before_send(self):
        self.trial("revoked_before_send")

    def test_replacement_before_send(self):
        self.trial("replacement_before_send")

    def test_revoked_after_present(self):
        self.trial("revoked_after_present")
