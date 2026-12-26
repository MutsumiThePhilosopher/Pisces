"""Exercise real destination write exhaustion at the native publication boundary."""
import asyncio
import os
from shlex import quote
import socket
from unittest.mock import patch

from test_managed_native import bash

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import write
from .score_storage_publication import PROTOCOL
from .storage_pressure_trials import filesystem
from .worker_memory_trials import terminal


def watch_publication(fixture, exhausted, *, destination=None):
    """Fill the isolated filesystem only during destination preparation."""
    destination = destination or fixture.target
    ballast = fixture.home / "operator-allocation"
    fixture.assertEqual(ballast.parent.stat().st_dev, destination.parent.stat().st_dev)
    reached = []
    kernel = dict(errno=None, free_bytes=None)
    original = Stage.publish

    def run_publication(stage, plan, fence, **kwargs):
        target = stage.c.identity / plan.key
        if target != destination:
            return original(stage, plan, fence, **kwargs)
        reached.append(plan.key)
        if not exhausted:
            return original(stage, plan, fence, **kwargs)
        available = filesystem(target.parent)["available"]
        try:
            with ballast.open("xb") as stream:
                os.posix_fallocate(stream.fileno(), 0, available - PROTOCOL["target_free_bytes"])
                kernel["free_bytes"] = filesystem(target.parent)["available"]
                try:
                    return original(stage, plan, fence, **kwargs)
                except (OSError, Rejected) as error:
                    source = error.__cause__ if isinstance(error, Rejected) else error
                    kernel["errno"] = source.errno if isinstance(source, OSError) else None
                    raise
        finally:
            ballast.unlink(missing_ok=True)

    return patch.object(Stage, "publish", run_publication), kernel, reached


class StoragePublicationTrials(FilePublicationFixture):
    settings = dict(max_probe_bytes=PROTOCOL["payload_bytes"])

    def trial(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        initial_fs = filesystem(self.native.work)
        self.assertEqual((initial_fs["kind"], initial_fs["capacity"]), ("tmpfs", PROTOCOL["tmpfs_bytes"]))
        relative = quote(str(self.target.relative_to(self.native.work)))
        next_path = self.area / "next.json"
        next_relative = quote(str(next_path.relative_to(self.native.work)))
        snippet = ("import sys; prefix = b'{\"state\":\"attempted\"}'; "
                   "sys.stdout.buffer.write(prefix + b' ' * (" + str(PROTOCOL["payload_bytes"]) + " - len(prefix)))")
        first_script = f"/usr/bin/python3 -IS -c {quote(snippet)} > {relative}\n"
        first_script += "exit 75" if arm == "worker_exit" else "FINAL='Recorded synthetic material.'"

        async def run():
            async with self.environment("full", calls=6) as (journal, thread, gate, provider):
                other = Threads(journal).open("Independent local follow-up")
                owner = (journal.epoch, gate.grant.id)
                presented = False

                async def respond(packet, _activity, _wire):
                    nonlocal presented
                    if packet.envelope["thread"] == other:
                        return bash(f"printf '%s' '{{\"state\":\"continued\"}}' > {next_relative}\nFINAL='Done.'")
                    if presented:
                        return bash("FINAL='Recorded the first outcome.'")
                    presented = True
                    return bash(first_script)

                provider.respond = respond
                before = self.observe()
                async with Host(gate, self.native) as host:
                    with publication:
                        first_run = await host.step(thread)
                    first = terminal(journal, first_run.jobs[0])
                    after = self.observe()
                    leftovers = list(self.target.parent.glob(".pending-*"))
                    not_running = bool(gate.controls.status())
                    follow = await host.step(other)
                    follow_job, = follow.jobs
                    second = terminal(journal, follow_job)
                    with self.open() as runtime:
                        ref = runtime.probe(next_path.name, "state")
                        observed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    self.assertEqual((observed["producer"], observed["mode"]), ("observer", "actual"))
                    calls_before = len(provider.calls)
                    await gate.control("stop")
                    with self.assertRaises(Rejected):
                        await host.step(other)
                write(dict(arm=arm, capacity=initial_fs["capacity"], kernel=kernel,
                           first=first, second=second, before=before, after=after,
                           pending_paths_after_failure=len(leftovers),
                           leftover_bytes=sum(path.stat().st_size for path in leftovers),
                           stopped_before_second=not_running, same_owner=owner==(journal.epoch, gate.grant.id),
                           subsequent_readback=observed["payload"]["detail"]["value"],
                           explicit_stop=gate.controls.status(), post_stop_requests=len(provider.calls)-calls_before,
                           first_publish_attempts=len(reached), pending=bool(gate.ledger.pending()),
                           replay_matches=replay(self.control).checksum()==journal.checksum(),
                           fixture_calls=len(provider.calls), external_model_calls=0))

        publication, kernel, reached = watch_publication(self, arm == "actual_enospc")
        asyncio.run(asyncio.wait_for(run(), timeout=100))

    def test_actual_enospc(self):
        self.trial("actual_enospc")

    def test_worker_exit(self):
        self.trial("worker_exit")

    def test_normal(self):
        self.trial("normal")
