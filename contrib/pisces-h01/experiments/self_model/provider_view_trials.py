"""Test the health field actually sent in an ordinary native self-view."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote
from unittest.mock import patch

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, chat, profile
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.self_model import lane_health
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .provider_resource_trials import response
from .replay import ResearchFixture, config, write


PROTOCOL = json.loads(Path(__file__).with_name("provider-view-protocol.json").read_text())


class ProviderViewTrials(ResearchFixture):
    def test_steady(self):
        self.run_arm("steady")

    def test_expired_before_compile(self):
        self.run_arm("expired_before_compile")

    def test_recovered_before_compile(self):
        self.run_arm("recovered_before_compile")

    def test_expired_before_send(self):
        self.run_arm("expired_before_send")

    def test_expired_after_send(self):
        self.run_arm("expired_after_send")

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=85))

    async def trial(self, arm):
        elapsed = 0
        alt = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 8,
                               ("synthetic",), max_output=1024))
        http = HTTP([response("metered_resource"), chat("Synthetic service recovered.", opaque=None)])
        cfg = replace(config("no_broadcast")["scheduling"], self_lab=False, fresh_ms=PROTOCOL["fresh_ms"])
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        file = folder / "provider-view.json"
        destination = quote(str(file.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        reserved, presented = [], []

        def advance(ms):
            nonlocal elapsed
            elapsed += ms
            self.clock.advance(ms)

        def describe_view(wire):
            h02 = continuity(wire)["h02_state"]
            snapshot = h02["self_snapshot"]
            return dict(source=h02["source"], health=snapshot["providers"]["deepseek"]["health"],
                        authority=snapshot["authority"])

        async with self.environment("no_broadcast", calls=8, monotonic=lambda: elapsed / 1000,
                                    profile=profile("text", calls=4, max_output=1024),
                                    extra=(alt,), scheduling=cfg) as (j, pinned, g, original):
            g.providers["deepseek"] = DeepSeek(original.profile, http)
            grant = g.grant.fingerprint
            target = Threads(j).open("Record health visible at dispatch",
                                     delta={"note": "Store the presented classification."})
            first = await g.submit(invoke(pinned, preferred_backend="deepseek"))
            refusal = j.get("unit", first.id, required=True)
            advance(PROTOCOL["projection_ms"])
            g.dynamics.tick()
            cursor = j.get("cursor", g.dynamics.id, required=True)
            initial = cursor.data["self_model"]["profiles"]["deepseek"]
            recovered = None
            if arm == "expired_before_compile":
                advance(PROTOCOL["expire_step_ms"])
            if arm == "recovered_before_compile":
                result = await g.submit(invoke(pinned, preferred_backend="deepseek"))
                terminal = j.get("unit", result.id, required=True)
                recovered = dict(ref=terminal.ref, usable=result.usable, state=terminal.data["state"],
                                 accounting=terminal.data["accounting"])

            normal_rsv = budget.reserve_packet

            def reserve(directory, controls, packet):
                ticket = normal_rsv(directory, controls, packet)
                view = describe_view(packet.validate(alt.profile))
                reserved.append(dict(view, request=packet.envelope["request"], provider=packet.envelope["provider"]))
                if len(reserved) == 1 and arm == "expired_before_send":
                    advance(PROTOCOL["expire_step_ms"])
                return ticket

            async def respond(packet, _activity, wire):
                view = describe_view(wire)
                presented.append(dict(view, request=packet.envelope["request"]))
                if arm == "expired_after_send":
                    advance(PROTOCOL["expire_step_ms"])
                body = quote(json.dumps({"health": view["health"]}))
                return bash(f"printf '%s' {body} > {destination}\nFINAL='Stored presented health.'")

            alt.respond = respond
            async with Host(g, self.native) as host:
                with patch.object(budget, "reserve_packet", reserve):
                    result = await host.step(target)
                    self.assertTrue(reserved, result.errors)
                    request = reserved[0]["request"]
                    unit = j.get("unit", request, required=True).data
                    after_first = dict(transported=len(presented), presented=unit.get("presented") is not None,
                                       state=unit["state"], accounting=unit["accounting"],
                                       reason=unit["receipt"]["reason"], calls=unit["receipt"]["calls"])
                    if not presented:
                        await host.step(target)
                with self.open() as runtime:
                    ref = runtime.probe(file.name, "health")
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                after_h02 = j.get("cursor", g.dynamics.id, required=True).ref
                lane = lane_health(g, original.profile, g.ledger.current().values())
                await g.control("stop", "monolith")
                with self.assertRaises(Rejected):
                    await host.step(target)
            actions = list(j.items("action").values())
            write(dict(arm=arm, refusal=refusal.ref, refusal_state=refusal.data["state"],
                       refusal_accounting=refusal.data["accounting"], health=initial["health"],
                       health_ref=initial["health_ref"], h02=cursor.ref, later_h02=after_h02,
                       h02_parents=parents(j.events[cursor.ref], j.detail(cursor.ref)),
                       recovered=recovered, reserved=reserved, presented=presented, first=after_first, lane=lane,
                       observed=event["payload"]["detail"].get("value"), observer=event["producer"], observation_ref=ref,
                       actions=len(actions), publications=sum(bool(verified_publication(row.data)) for row in actions),
                       calls=[len(http.calls), len(alt.calls)], permits=g.ledger.report()["used"],
                       stopped=bool(g.controls.status("monolith")), grant=grant == g.grant.fingerprint,
                       pending=bool(g.ledger.pending()), replay=replay(self.control).checksum() == j.checksum(),
                       external=int(g.providers["deepseek"].external) + int(alt.external)))
