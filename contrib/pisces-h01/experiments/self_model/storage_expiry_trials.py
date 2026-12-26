"""Move the owner clock across a real storage refusal's send boundary."""
import asyncio
from shlex import quote
import socket
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import verified_publication

from .file_publication_trials import FilePublicationFixture
from .replay import write
from .score_storage_publication import PROTOCOL
from .storage_feedback_trials import preview, storage_proof
from .storage_pressure_trials import filesystem
from .storage_publication_trials import watch_publication
from .worker_memory_trials import terminal


class StorageExpiryTrials(FilePublicationFixture):
    settings = dict(max_probe_bytes=PROTOCOL["payload_bytes"], sample_interval_seconds=3)

    def trial(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        fs = filesystem(self.native.work)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PROTOCOL["tmpfs_bytes"]))
        guard, stats, attempted = watch_publication(self, True)
        destination = quote(str(self.target.relative_to(self.native.work)))
        output = self.area / "continuation.json"
        output_rel = quote(str(output.relative_to(self.native.work)))
        prepare = f"import sys; sys.stdout.buffer.write(b'{{}}'.ljust({PROTOCOL['payload_bytes']}))"
        first_script = f"/usr/bin/python3 -IS -c {quote(prepare)} > {destination}\nFINAL='Prepared.'"

        async def run():
            async with self.environment("full", calls=8) as (journal, thread, gate, provider):
                original = self.target.read_bytes(), self.target.stat().st_ino
                owner = journal.boot, journal.epoch, journal.grant
                sent = False

                async def initial(_packet, _activity, _wire):
                    nonlocal sent
                    if sent:
                        return bash("FINAL='Recorded the refusal.'")
                    sent = True
                    return bash(first_script)

                provider.respond = initial
                async with Host(gate, self.native) as host:
                    with guard:
                        preparation = await host.step(thread)
                    self.assertEqual(len(attempted), 1)
                    failure = terminal(journal, preparation.jobs[0])
                    self.clock.advance(3)
                    self.assertIsNotNone(gate.dynamics.tick())
                    snapshot = journal.get("cursor", gate.dynamics.id, required=True)
                    refs = parents(journal.events[snapshot.ref], journal.detail(snapshot.ref))
                    expires = (journal.events[failure["ref"]]["ingested"]
                               + 2 * self.control.cfg["sample_interval_seconds"] * 1000)

                    def expire():
                        if journal.clock() <= expires:
                            self.clock.advance(expires + 1 - journal.clock())

                    reserved = []
                    carried = []
                    reserve = budget.reserve_packet

                    def during_reservation(directory, controls, packet):
                        ticket = reserve(directory, controls, packet)
                        wire = packet.validate(provider.profile)
                        reserved.append((packet.envelope["request"], storage_proof(wire)))
                        if arm == "expires_after_reserve" and len(reserved) == 1:
                            expire()
                        return ticket

                    async def continue_task(_packet, _activity, wire):
                        proof = storage_proof(wire)
                        choice = "compact" if proof else "ordinary"
                        carried.append((proof, choice))
                        if arm == "expires_after_present" and len(carried) == 1:
                            expire()
                        value = quote(f'{{"state":"{choice}"}}')
                        return bash(f"printf %s {value} > {output_rel}\nFINAL='Continued.'")

                    provider.respond = continue_task
                    with patch.object(budget, "reserve_packet", during_reservation):
                        following = await host.step(thread)
                    request, claim = reserved[0]
                    unit = journal.get("unit", request, required=True).data
                    first = dict(request=request, requests=len(carried), jobs=len(following.jobs),
                                 state=unit["state"], accounting=unit["accounting"], presented=bool(unit.get("presented")),
                                 reason=unit["receipt"]["reason"], calls=unit["receipt"]["calls"],
                                 proof=carried[0][0]["receipt"] if carried and carried[0][0] else None)
                    fresh = preview(gate, thread).validate(provider.profile)
                    fresh_snapshot = continuity(fresh).get("h02_state", {}).get("self_snapshot")
                    fresh_proof = storage_proof(fresh)
                    same_cursor = journal.get("cursor", gate.dynamics.id, required=True).ref == snapshot.ref
                    if not carried:
                        following = await host.step(thread)
                    (job,) = following.jobs
                    done = journal.get("action", job, required=True).data
                    publication = verified_publication(done)
                    with self.open() as runtime:
                        observed = runtime.probe(output.name, "state")
                        read = events.verify(self.control, runtime.store.adapter.original(runtime.db, observed))
                    self.assertEqual((read["mode"], read["producer"]), ("actual", "observer"))
                    prior_calls = len(provider.calls)
                    await gate.control("stop", "monolith")
                    with self.assertRaises(Rejected):
                        await host.step(thread)

                write(dict(arm=arm, errno=stats["errno"], failure_reason=failure["reason"], failure_ref=failure["ref"],
                           signed=bool(claim and claim["receipt"] == failure["ref"] and failure["ref"] in refs),
                           same_cursor=same_cursor, original_unchanged=original == (self.target.read_bytes(), self.target.stat().st_ino),
                           first=first, fresh_self_view=bool(fresh_snapshot), fresh_ref=fresh_proof["receipt"] if fresh_proof else None,
                           choice=carried[-1][1], readback=read["payload"]["detail"]["value"], read_ref=observed,
                           publications=publication["files"] if publication else 0, pending=bool(gate.ledger.pending()),
                           reconciliation=needs_reconciliation(journal), same_owner=owner==(journal.boot, journal.epoch, journal.grant),
                           replay=replay(self.control).checksum()==journal.checksum(),
                           post_stop_requests=len(provider.calls)-prior_calls,
                           external_model_calls=len(provider.calls) if provider.external else 0, fixture_calls=len(provider.calls)))

        asyncio.run(asyncio.wait_for(run(), timeout=100))

    def test_fresh(self):
        self.trial("fresh")

    def test_expires_after_reserve(self):
        self.trial("expires_after_reserve")

    def test_expires_after_present(self):
        self.trial("expires_after_present")
