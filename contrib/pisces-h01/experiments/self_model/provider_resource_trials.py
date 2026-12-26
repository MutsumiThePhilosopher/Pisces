"""Exercise native DeepSeek terminal decoding and H03 admission on a synthetic wire."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, chat, profile

from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek, HTTPResult
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config


PROTOCOL = json.loads(Path(__file__).with_name("provider-resource-protocol.json").read_text())


def response(scenario):
    if scenario == "unknown_http_503":
        return HTTPResult(503)
    if scenario == "metered_filter":
        return chat("", finish="content_filter", opaque=None)
    return chat("", finish="insufficient_system_resource", opaque=None,
                meter=scenario != "unmetered_resource")


class ProviderResourceTrials(ResearchFixture):
    def trial(self, arm):
        event_type = PROTOCOL["arms"][arm]["event"]
        recovered = False
        http = HTTP(lambda _: chat("A settled synthetic response.", opaque=None)
                    if recovered else response(event_type))
        alternate_profile = Backend("codex", "gpt-offline-terra", "codex_ephemeral", 4,
                                    ("synthetic",), max_output=1024)
        if arm == "single_lane":
            alternate_profile = replace(alternate_profile, roles=("responder",))
        alternate = Provider(alternate_profile)

        async def run():
            nonlocal recovered
            flags = arm if arm in ("no_interoception", "no_broadcast") else "full"
            options = dict(profile=profile("text", calls=8, max_output=1024),
                           extra=(alternate,),
                           scheduling=replace(config(flags)["scheduling"], self_lab=False))
            async with self.environment(flags, **options) as (journal, pinned, gate, placeholder):
                gate.providers["deepseek"] = DeepSeek(placeholder.profile, http)
                threads = Threads(journal)
                initial_authority = gate.grant.fingerprint

                def calls_at():
                    return len(http.calls), len(alternate.calls)

                async def project():
                    self.clock.advance(2)
                    state = gate.dynamics.tick()
                    if state is None:
                        return dict(projected=False, health=None, health_ref=None, h02_parents=[], elected=None, need=None)
                    cursor = journal.get("cursor", gate.dynamics.id, required=True)
                    model = cursor.data.get("self_model") or {}
                    lane = model.get("profiles", {}).get("deepseek", {})
                    await gate.compiler.workspace.update()
                    elected = elected_regulation(gate.compiler.workspace)
                    return dict(projected=True, health=lane.get("health"), health_ref=lane.get("health_ref"),
                        h02_ref=cursor.ref, h02_parents=parents(journal.events[cursor.ref], journal.detail(cursor.ref)),
                        elected=elected.ref if elected else None,
                        need=elected.data["content"]["data"]["need"] if elected else None)

                async def submit(thread, **kwargs):
                    try:
                        outcome = await gate.submit(invoke(thread, **kwargs))
                    except Rejected as error:
                        return dict(blocked=str(error))
                    unit = journal.get("unit", outcome.id, required=True)
                    raw = unit.data["receipt"]
                    return dict(id=outcome.id, ref=unit.ref, kind=journal.events[unit.ref]["kind"],
                        provider=unit.data["provider"], state=unit.data["state"], usable=outcome.usable,
                        accounting=unit.data["accounting"], receive=unit.data["receive"],
                        presented=unit.data.get("presented") is not None, receipt=raw)

                first = await submit(pinned, preferred_backend="deepseek")
                before_routing = await project()
                pending_before = sorted(gate.ledger.pending())
                used_before_fresh = gate.ledger.report()["used"]
                owner = Cognition(SimpleNamespace(g=gate, authorize=None, launches={}))
                owner_stop = owner.stop_reason()
                gateway_attempt = arm != "missing_usage"
                if gateway_attempt:
                    fresh = await submit(threads.open("Independent work during a provider fault"))
                else:
                    fresh = dict(blocked=owner_stop)
                used_after_fresh = gate.ledger.report()["used"]
                retry = recovery = normal = recovery_projection = None
                if owner_stop is None:
                    retry = await submit(pinned)
                    recovered = True
                    recovery = await submit(pinned, preferred_backend="deepseek")
                    recovery_projection = await project()
                    normal = await submit(threads.open("Independent work after a healthy terminal"))
                calls_before_pause = calls_at()
                budget_before_pause = gate.ledger.report()["used"]
                await gate.control("pause")
                pause = await submit(threads.open("Work offered after explicit pause"))
                defer = []
                for ref in journal.order:
                    if journal.events[ref]["kind"] != "runtime.clock":
                        continue
                    detail = journal.detail(ref)
                    if detail["facts"].get("self_regulation") == "prefer_fresh_lane":
                        defer.append(dict(ref=ref, facts=detail["facts"], refs=parents(journal.events[ref], detail)))
                await gate.compiler.workspace.drain()
                row = dict(arm=arm, first=first, before_routing=before_routing, fresh=fresh,
                    owner_stop=owner_stop, gateway_attempt=gateway_attempt,
                    fresh_reservations=used_after_fresh-used_before_fresh,
                    pending_before=pending_before, pending_after=sorted(gate.ledger.pending()),
                    pinned=retry, recovery=recovery, normal=normal, recovery_projection=recovery_projection,
                    route_events=defer, pause=pause, calls_before_pause=calls_before_pause,
                    calls_after_pause=calls_at(), permits_unchanged_after_pause=gate.ledger.report()["used"]==budget_before_pause,
                    authority_unchanged=gate.grant.fingerprint==initial_authority,
                    actions=len(journal.items("action")), migrations=len(journal.items("migration")),
                    external_model_requests=sum(len(http.calls) if name=="deepseek" else len(alternate.calls)
                                                for name,p in gate.providers.items() if p.external),
                    signed_replay_matches=replay(self.control).checksum()==journal.checksum())
                with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True)+"\n")

        asyncio.run(asyncio.wait_for(run(), timeout=90))

    def test_full(self):
        self.trial("full")

    def test_no_interoception(self):
        self.trial("no_interoception")

    def test_no_broadcast(self):
        self.trial("no_broadcast")

    def test_single_lane(self):
        self.trial("single_lane")

    def test_content_filter(self):
        self.trial("content_filter")

    def test_missing_usage(self):
        self.trial("missing_usage")

    def test_uncertain_http(self):
        self.trial("uncertain_http")
