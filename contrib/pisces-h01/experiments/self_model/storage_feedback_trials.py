"""Measure whether prior native ENOSPC changes one authorized continuation."""
import asyncio
from shlex import quote
import socket

from continuity_fixture import invoke
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_view import live
from pisces_h01.continuity.journal import parents, replay, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import write
from .score_storage_publication import PROTOCOL
from .storage_pressure_trials import filesystem
from .storage_publication_trials import watch_publication
from .worker_memory_trials import terminal


def storage_proof(wire):
    return continuity(wire).get("h02_state", {}).get("self_snapshot", {}).get("storage_refusal")


class StorageFeedbackTrials(FilePublicationFixture):
    settings = dict(max_probe_bytes=PROTOCOL["payload_bytes"])

    def trial(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        fs = filesystem(self.native.work)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PROTOCOL["tmpfs_bytes"]))
        publication, kernel, attempted = watch_publication(self, arm in {"actual_enospc", "disabled_input"})
        target = quote(str(self.target.relative_to(self.native.work)))
        next_path = self.area / "next.json"
        next_relative = quote(str(next_path.relative_to(self.native.work)))
        snippet = ('import sys; prefix = b\'{"state":"attempted"}\'; '
                   f'sys.stdout.buffer.write(prefix.ljust({PROTOCOL["payload_bytes"]}))')
        first_script = f"/usr/bin/python3 -IS -c {quote(snippet)} > {target}\n"
        first_script += ("printf '%s\\n' storage_exhausted\nexit 75" if arm == "worker_exit"
                         else "FINAL='Recorded synthetic material.'")

        async def run():
            setup = "no_interoception" if arm == "disabled_input" else "full"
            async with self.environment(setup, calls=6) as (journal, thread, gate, provider):
                owner = (journal.boot, journal.epoch, journal.grant)
                other = Threads(journal).open("Unrelated synthetic task")
                allowed = {"synthetic"}

                def compile_only(subject, role="monolith"):
                    invocation = invoke(subject, role=role)
                    gate.sessions.check("codex", role, allowed)
                    policy = gate.sessions.policy("codex", invocation)
                    binding = gate.sessions.new(subject, role, "codex", 1, policy=policy)
                    return gate.compiler.compile(invocation, binding, uuid4(), gate.ledger.remaining())[0]

                sent = False

                async def initial(_packet, _activity, _wire):
                    nonlocal sent
                    if sent:
                        return bash("FINAL='Recorded the first outcome.'")
                    sent = True
                    return bash(first_script)

                before = self.observe()
                async with Host(gate, self.native) as host:
                    provider.respond = initial
                    with publication:
                        first_run = await host.step(thread)
                    first = terminal(journal, first_run.jobs[0])
                    after = self.observe()
                    leftovers = len(list(self.target.parent.glob(".pending-*")))
                    worker_text = any("storage_exhausted" in row.get("stdout", "").splitlines()
                                      for row in self.native.rows("shell-output") if row.get("run_id") == first_run.run)
                    self.clock.advance(4)
                    self.assertIsNotNone(gate.dynamics.tick())
                    cursor = journal.get("cursor", gate.dynamics.id, required=True)
                    refs = parents(journal.events[cursor.ref], journal.detail(cursor.ref))
                    signed_source = ((cursor.data.get("self_model") or {}).get("storage_refusal") == first["ref"]
                                     and first["ref"] in refs)
                    packet = compile_only(thread)
                    part = next(p for p in packet.manifest["included"] if p["kind"] == "h02_state")
                    preflight_live = live(gate, part, thread, allowed, before_dispatch=True)
                    outside = storage_proof(compile_only(other).validate(provider.profile))
                    responder = storage_proof(compile_only(thread, "responder").validate(provider.profile))
                    observed = []

                    async def continue_task(packet, _activity, wire):
                        self.assertEqual(packet.envelope["thread"], thread)
                        if observed:
                            return bash("FINAL='Continuation recorded.'")
                        proof = storage_proof(wire)
                        choice = "compact" if proof else "ordinary"
                        observed.append((proof, choice, packet.envelope["request"]))
                        content = quote(f'{{"state":"{choice}"}}')
                        return bash(f"printf %s {content} > {next_relative}\nFINAL='Done.'")

                    provider.respond = continue_task
                    follow = await host.step(thread)
                    follow_job, = follow.jobs
                    second = terminal(journal, follow_job)
                    (proof, chosen, request), = observed
                    self.assertEqual(follow.units[0], request)
                    with self.open() as runtime:
                        ref = runtime.probe(next_path.name, "state")
                        check = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    self.assertEqual((check["producer"], check["mode"]), ("observer", "actual"))
                    calls_before = len(provider.calls)
                    await gate.control("stop", "monolith")
                    after_live = live(gate, part, thread, allowed)
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    after_revoke_declined = not proof or not after_live

                write(dict(arm=arm, kernel=kernel, first=first, second=second, proof=proof,
                           outside=outside, responder=responder, after_revoke_declined=after_revoke_declined,
                           preflight_live=preflight_live, signed_source=signed_source,
                           before=before, after=after, leftovers=leftovers, worker_text_marker=worker_text,
                           choice_request=request, chosen=chosen, observed_choice=check["payload"]["detail"]["value"],
                           followup_read=ref, signed_cursor=cursor.ref, initial_publish_attempts=len(attempted),
                           pending=bool(gate.ledger.pending()), same_owner=owner == (journal.boot, journal.epoch, journal.grant),
                           replay=replay(self.control).checksum() == journal.checksum(),
                           new_model_calls=len(provider.calls) if provider.external else 0,
                           fixture_calls=len(provider.calls), post_stop_requests=len(provider.calls) - calls_before))

        asyncio.run(asyncio.wait_for(run(), timeout=100))

    def test_kernel_refusal(self):
        self.trial("actual_enospc")

    def test_interoception_disabled(self):
        self.trial("disabled_input")

    def test_worker_output_control(self):
        self.trial("worker_exit")

    def test_normal_negative_control(self):
        self.trial("normal")
