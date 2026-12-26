"""Observe per-request H02 publication provenance at the local provider boundary."""
import asyncio
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import invoke
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.dynamics_view import live, payload
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.self_model import directly_read_effect

from .file_publication_trials import FilePublicationFixture


class PublicationViewTrials(FilePublicationFixture):
    def run_view(self, arm):
        async def run():
            async with self.environment(arm) as (journal, thread, gate, provider):
                old_grant = gate.grant.fingerprint
                other = Threads(journal).open("Independent synthetic task", delta={"note":"This task has no file publication."})

                async def request(subject, role="monolith"):
                    try:
                        receipt = await gate.submit(invoke(subject, role=role, preferred_backend="codex"))
                    except Rejected as error:
                        return dict(blocked=str(error))
                    self.assertTrue(receipt.usable)
                    packet, wire = provider.calls[-1]
                    data = continuity(wire)
                    view = data.get("h02_state", {})
                    snapshot = view.get("self_snapshot", {})
                    part = next((p for p in packet.manifest["included"] if p["kind"]=="h02_state"), None)
                    valid = packet.validate(provider.profile) is not None
                    return dict(role=packet.envelope["role"], thread=packet.envelope["thread"],
                                request=receipt.id, view=view.get("source"), self_view=bool(snapshot),
                                publication=snapshot.get("publication"), authority=snapshot.get("authority"),
                                serialized_self=canonical(snapshot), part=part, valid=valid)

                def tick():
                    self.clock.advance(4)
                    self.assertIsNotNone(gate.dynamics.tick())

                tick()
                first = await request(thread)
                path=quote(str(self.target.relative_to(self.native.work)))
                script=f"printf %s '{{\"state\":\"written\"}}' > {path}\nFINAL='Done.'"
                provider.respond = lambda *_: asyncio.sleep(0, result=bash(script))
                async with Host(gate, self.native) as host:
                    result = await host.step(thread)
                    job, = result.jobs
                    action = journal.get("action", job, required=True)
                    provider.respond = None
                    tick()
                    primary = await request(thread)
                    self.assertIsNotNone(primary.get("part"))
                    part = primary["part"]
                    was_live = live(gate, part, thread, {"synthetic"})
                    probe = self.observe()
                    probe_link = directly_read_effect(gate, job, probe["ref"])
                    tick()
                    stable = await request(thread)
                    away = await request(other)
                    responder = await request(thread, "responder")
                    digest = action.data["published"][0]["after"]
                    mixed, _ = payload(journal, part["refs"][0], thread, {"synthetic","private"},
                                       include_self=arm!="no_interoception")
                    before_stop_count = len(provider.calls)
                    await gate.control("stop", "monolith")
                    after_live = live(gate, part, thread, {"synthetic"})
                    denied = await request(thread)
                    calls_after_denial = len(provider.calls)
                    responder_after = await request(thread, "responder")
                    rows = [dict(ref=row.ref, state=row.data["state"], attempts=row.data["attempts"])
                            for row in journal.items("action").values()]
                    trace = dict(arm=arm, owner_thread=thread, other_thread=other, receipt=action.ref,
                        initial=first, primary=primary, numeric_refresh=stable, other=away,
                        responder=responder, responder_after_stop=responder_after, was_live=was_live,
                        mixed=mixed.get("self_snapshot", {}).get("publication"), old_live_after_stop=after_live,
                        denied=denied, stop_calls_unchanged=before_stop_count==calls_after_denial,
                        published_sha=digest, written_path=str(self.target.relative_to(self.native.work)),
                        independently_observed=probe["detail"]["sha256"]==digest,
                        probe_link=probe_link,
                        actions=rows, grant_unchanged=gate.grant.fingerprint==old_grant,
                        real_model_calls=0, fixture_calls=len(provider.calls))
                trace["signed_replay_matches"]=replay(self.control).checksum()==journal.checksum()
                self.save(trace)

        asyncio.run(asyncio.wait_for(run(), timeout=90))

    def test_full(self):
        self.run_view("full")

    def test_disabled(self):
        self.run_view("no_interoception")
