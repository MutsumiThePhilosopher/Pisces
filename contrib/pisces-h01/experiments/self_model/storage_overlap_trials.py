"""Run two overlapping recovery windows on the native Journal and Broker."""
import asyncio
from shlex import quote
import socket

from test_managed_native import bash

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_view import live
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import write
from .score_storage_publication import PROTOCOL
from .storage_feedback_trials import preview, storage_proof
from .storage_pressure_trials import filesystem
from .storage_publication_trials import watch_publication
from .worker_memory_trials import terminal


def receipt(wire):
    proof = storage_proof(wire)
    return proof["receipt"] if proof else None


class StorageOverlapTrials(FilePublicationFixture):
    settings = dict(max_probe_bytes=PROTOCOL["payload_bytes"])

    def trial(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        fs = filesystem(self.native.work)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PROTOCOL["tmpfs_bytes"]))
        second = self.area / "second.json"
        second.write_bytes(self.target.read_bytes())
        destinations = (self.target, second)
        followups = (self.area / "first-followup.json", self.area / "second-followup.json")

        def relative(path):
            return quote(str(path.relative_to(self.native.work)))

        async def run():
            mode = "full" if arm == "full" else "no_interoception"
            async with self.environment(mode, calls=10) as (journal, first_thread, gate, provider):
                threads = Threads(journal)
                subjects = (first_thread, threads.open("Separate synthetic write"))
                unrelated = threads.open("Synthetic negative control")
                owner = (journal.boot, journal.epoch, journal.grant)
                interval = 2 * self.control.cfg["sample_interval_seconds"] * 1000
                allowed = {"synthetic"}

                def compile_view(thread, role="monolith"):
                    packet = preview(gate, thread, role)
                    return receipt(packet.validate(provider.profile)), packet

                async def refused(host, thread, target):
                    original = target.read_bytes(), target.stat().st_ino
                    guard, stats, attempted = watch_publication(self, True, destination=target)
                    source = f"import sys; sys.stdout.buffer.write(b'{{}}'.ljust({PROTOCOL['payload_bytes']}))"
                    first = f"/usr/bin/python3 -IS -c {quote(source)} > {relative(target)}\nFINAL='Prepared.'"
                    sent = False

                    async def respond(_packet, _activity, _wire):
                        nonlocal sent
                        if sent:
                            return bash("FINAL='Noted the result.'")
                        sent = True
                        return bash(first)

                    provider.respond = respond
                    with guard:
                        outcome = await host.step(thread)
                    self.assertEqual(len(attempted), 1)
                    protected = original == (target.read_bytes(), target.stat().st_ino)
                    self.assertFalse(list(target.parent.glob(".pending-*")))
                    return terminal(journal, outcome.jobs[0]), stats["errno"], protected

                async def continuation(host, thread, target):
                    choices = []

                    async def respond(packet, _activity, wire):
                        self.assertEqual(packet.envelope["thread"], thread)
                        ref = receipt(wire)
                        choice = "compact" if ref else "ordinary"
                        choices.append((ref, choice))
                        value = quote(f'{{"state":"{choice}"}}')
                        return bash(f"printf %s {value} > {relative(target)}\nFINAL='Continued.'")

                    provider.respond = respond
                    result = await host.step(thread)
                    job, = result.jobs
                    choice, = choices
                    with self.open() as runtime:
                        ref = runtime.probe(target.name, "state")
                        read = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    self.assertEqual((read["producer"], read["mode"]), ("observer", "actual"))
                    finished = terminal(journal, job)
                    self.assertEqual((finished["thread"], finished["state"]), (thread, "finished"))
                    return *choice, read["payload"]["detail"]["value"], finished["publication"]["files"], ref

                async with Host(gate, self.native) as host:
                    a = await refused(host, subjects[0], destinations[0])
                    self.clock.advance(interval // 2)
                    b = await refused(host, subjects[1], destinations[1])
                    self.clock.advance(4)
                    self.assertIsNotNone(gate.dynamics.tick())
                    capture = journal.get("cursor", gate.dynamics.id, required=True)
                    roots = set(parents(journal.events[capture.ref], journal.detail(capture.ref)))
                    presented = [compile_view(task)[0] for task in subjects]
                    responder = [compile_view(task, "responder")[0] for task in subjects]
                    outside = compile_view(unrelated)[0]
                    result = [await continuation(host, task, target)
                              for task, target in zip(subjects, followups, strict=True)]
                    first_at = journal.events[a[0]["ref"]]["ingested"]
                    self.clock.advance(first_at + interval + 1 - journal.clock())
                    self.assertIsNotNone(gate.dynamics.tick())
                    old, _ = compile_view(subjects[0])
                    still_current, packet = compile_view(subjects[1])
                    part = next(p for p in packet.manifest["included"] if p["kind"] == "h02_state")
                    count = len(provider.calls)
                    await gate.control("stop", "monolith")
                    with self.assertRaises(Rejected):
                        await host.step(subjects[1])
                    revoked = still_current is None or not live(gate, part, subjects[1], allowed)

                initial, errors, protected = map(list, zip(a, b, strict=True))
                # A generic latest-operation reference alone is not evidence
                # that the task-specific projection had authenticated input.
                signed = [shown is not None and shown == event["ref"] and shown in roots
                          for shown, event in zip(presented, initial, strict=True)]
                carried, selected, readback, publications, read_refs = map(list, zip(*result, strict=True))
                write(dict(arm=arm, initial=initial, errno=errors, protected=protected, presented=presented,
                           signed_parents=signed, unrelated=outside, responder=responder, carried=carried,
                           choices=selected, readback=readback, read_refs=read_refs, publications=publications,
                           after_tick=[old, still_current], newer_revoked=revoked, capture=capture.ref,
                           same_owner=owner == (journal.boot, journal.epoch, journal.grant),
                           pending=bool(gate.ledger.pending()), replay=replay(self.control).checksum()==journal.checksum(),
                           after_stop_requests=len(provider.calls)-count,
                           new_model_calls=len(provider.calls) if provider.external else 0, fixture_calls=count))

        asyncio.run(asyncio.wait_for(run(), timeout=100))

    def test_overlapping_windows(self):
        self.trial("full")

    def test_disabled_control(self):
        self.trial("disabled")
