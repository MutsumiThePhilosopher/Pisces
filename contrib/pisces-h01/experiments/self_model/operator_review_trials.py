"""Exercise the actual owner closure after typed, synthetic provider receipts."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase, Provider, invoke
from deep_fixture import HTTP, chat, profile
from test_managed_native import bash

from pisces_h01.codec import Rejected, millis
from pisces_h01.continuity.cognitiond import Cognition, needs_reconciliation
from pisces_h01.continuity.journal import Journal, parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek, HTTPResult
from pisces_h01.continuity.threads import Threads

from .observe_autonomy import ObservationStream
from .replay import config


def frame(case):
    if case == "normal":
        return chat(bash("FINAL='Finished local fixture.'"))
    if case == "transport_unknown":
        return HTTPResult(503)
    return chat("", finish="insufficient_system_resource", opaque=None, meter=case == "metered_refusal")


class OperatorReviewTrials(AsyncCase):
    def compare(self, case):
        async def run():
            self.clock.t = millis()
            clock = dict(now=self.clock, monotonic=lambda: self.clock() / 1000)
            journal = Journal(self.control, clock=self.clock, monotonic=clock["monotonic"])
            schedule = replace(config("full")["scheduling"], exploration=False, self_lab=False)
            http = HTTP([frame(case)])
            spare = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 2, ("synthetic",),
                                     max_output=1024, roles=("responder",)))
            async with self.env(journal=journal, clock=clock, profile=profile("tools", calls=4, max_output=1024), extra=(spare,),
                                calls=4, rounds=1, rest_ms=0, scheduling=schedule,
                                options=config("full")["options"]) as (j, tid, g, placeholder):
                g.providers["deepseek"] = DeepSeek(placeholder.profile, http)
                fingerprint = g.grant.fingerprint
                async with Host(g, self.native) as host:
                    owner = Cognition(host)
                    if case == "operator_force":
                        drain = g.drain

                        async def force_after_drain():
                            await drain()
                            if not g.controls.reason:
                                await g.control("force")

                        g.drain = force_after_drain
                    status = await owner.run()
                    closure, = [ref for ref in j.order if j.events[ref]["kind"] == "runtime.closed"]
                    raw = j.detail(closure)
                    unit, = g.ledger.current().values()
                    signed_refs = parents(j.events[closure], raw)
                    control = [ref for ref in j.order if j.events[ref]["kind"] == "runtime.control"]
                    parent_is_current = all(j.events[r]["grant"] == j.grant and j.events[r]["epoch"] == j.epoch
                                            for r in signed_refs if r in j.events)
                    pending = len(g.ledger.pending())
                    reconciliation = needs_reconciliation(j)
                    blocked = False
                    try:
                        await g.submit(invoke(Threads(j).open("Independent task after closure")))
                    except Rejected:
                        blocked = True
                emitted = ObservationStream(self.control, g.grant.id).poll()
                observed, = [row for row in emitted if row["kind"] == "runtime.closed"]
                row = dict(case=case, phase=status["phase"], attempts=status["started"], returned=status["ended"],
                           unit=dict(ref=unit.ref, kind=j.events[unit.ref]["kind"], state=unit.data["state"],
                                     accounting=unit.data["accounting"], reason=unit.data["receipt"].get("reason")),
                           closure=dict(ref=closure, refs=signed_refs, facts=raw["facts"]), observed=observed,
                           transport_pending=pending, reconciliation=reconciliation, control_refs=control,
                           later_request_rejected=blocked, parent_is_current=parent_is_current,
                           calls=len(http.calls)+len(spare.calls), usage=g.ledger.report()["used"],
                           authority_unchanged=g.grant.fingerprint==fingerprint,
                           effects=sum(len(row.data.get("effects", ())) for row in j.items("action").values()),
                           correspondence=len(j.items("reply"))+len(j.items("part")),
                           external_requests=len(http.calls) if g.providers["deepseek"].external else 0,
                           signed_replay_matches=replay(self.control).checksum()==j.checksum())
                with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), 70))

    def test_normal(self):
        self.compare("normal")

    def test_metered_refusal(self):
        self.compare("metered_refusal")

    def test_unmetered(self):
        self.compare("unmetered")

    def test_transport_unknown(self):
        self.compare("transport_unknown")

    def test_operator_force(self):
        self.compare("operator_force")
