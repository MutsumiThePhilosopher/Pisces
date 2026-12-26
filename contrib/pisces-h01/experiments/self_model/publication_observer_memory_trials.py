"""Use actual publication and Linux address-space limits to test audit recovery."""
import asyncio
from contextlib import contextmanager
import ctypes
from hashlib import file_digest
import mmap
import resource
from shlex import quote
import socket
from types import SimpleNamespace
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity import publication_storage
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage, verified_publication

from .process_memory_trials import independent_size
from .replay import ResearchFixture, write
from .score_publication_observer_memory import PLAN
from .storage_pressure_trials import filesystem


class PublicationObserverMemory(ResearchFixture):
    def exercise(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        fs = filesystem(area)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PLAN["tmpfs_bytes"]))
        target = area / "large.json"
        follow = area / "after-observation.json"
        planned, readback, publish = publication_storage.estimate, publication_storage.measure, Stage.publish
        trim = ctypes.CDLL(None).malloc_trim
        evidence = dict(arm=arm, intervention=None, real_publications=0, observer_attempts=0,
                        headroom_bytes=None, kernel_errno=None, limit_restored=True, largest_read_request=0)
        opening = publication_storage.plain_file

        @contextmanager
        def audited_open(path):
            with opening(path) as stream:
                def read(count):
                    evidence["largest_read_request"] = max(evidence["largest_read_request"], count)
                    return stream.read(count)

                yield SimpleNamespace(fileno=stream.fileno, read=read)

        def marked_publish(stage, plan, fence, **kwargs):
            result = publish(stage, plan, fence, **kwargs)
            if stage.c.identity / plan.key == target:
                evidence["real_publications"] += 1
            return result

        def estimate(stage, changes):
            if arm == "estimate_unavailable" and any(stage.c.identity / entry.key == target for entry in changes):
                evidence["intervention"] = arm
                raise MemoryError("synthetic estimate failure")
            return planned(stage, changes)

        def observe(stage, plan, forecast, intent):
            if stage.c.identity / plan.key != target:
                return readback(stage, plan, forecast, intent)
            evidence["observer_attempts"] += 1
            if arm == "measure_unavailable":
                evidence["intervention"] = arm
                with patch.object(publication_storage, "plain_file", side_effect=MemoryError("synthetic audit failure")):
                    return readback(stage, plan, forecast, intent)
            if arm == "external_change":
                evidence["intervention"] = arm
                with target.open("r+b") as data:
                    prefix = b'{"state":"'
                    if data.read(len(prefix)) != prefix:
                        raise AssertionError("unexpected published source")
                    data.write(b"outside")
            if arm != "limited":
                return readback(stage, plan, forecast, intent)
            trim(0)
            inherited = resource.getrlimit(resource.RLIMIT_AS)
            size = independent_size()
            soft = size + PLAN["address_space_headroom_bytes"]
            if inherited[0] != resource.RLIM_INFINITY and soft > inherited[0]:
                raise RuntimeError("inherited address-space limit below the frozen trial")
            resource.setrlimit(resource.RLIMIT_AS, (soft, inherited[1]))
            try:
                evidence["headroom_bytes"] = resource.getrlimit(resource.RLIMIT_AS)[0] - size
                try:
                    with mmap.mmap(-1, PLAN["payload_bytes"]):
                        pass
                except OSError as error:
                    evidence["kernel_errno"] = error.errno
                with patch.object(publication_storage, "plain_file", audited_open):
                    return readback(stage, plan, forecast, intent)
            finally:
                resource.setrlimit(resource.RLIMIT_AS, inherited)
                evidence["limit_restored"] = resource.getrlimit(resource.RLIMIT_AS) == inherited

        def command(path, state, width):
            prefix = f'{{"state":"{state}"}}'.encode()
            source = f"import sys; sys.stdout.buffer.write({prefix!r}.ljust({width}))"
            relative = quote(str(path.relative_to(self.native.work)))
            return bash(f"/usr/bin/python3 -IS -c {quote(source)} > {relative}\nFINAL='Recorded.'")

        async def run():
            async with self.environment("full", calls=7) as (j, thread, gate, provider):
                owner = j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]
                sent = False

                async def initial(_packet, _activity, _wire):
                    nonlocal sent
                    if sent:
                        return bash("FINAL='Observed the outcome.'")
                    sent = True
                    return command(target, "written", PLAN["payload_bytes"])

                async with Host(gate, self.native) as host:
                    self.assertIsNotNone(gate.dynamics.tick())
                    provider.respond = initial
                    with patch.object(Stage, "publish", marked_publish), \
                         patch.object(publication_storage, "estimate", estimate), \
                         patch.object(publication_storage, "measure", observe):
                        first = await host.step(thread)
                    row = j.get("action", first.jobs[0], required=True)
                    action = row.data
                    published = action.get("published") or []
                    terminal = j.events[row.ref]["seq"]
                    signed = any(any(change["id"] == action["id"] and change["data"].get("published") == published
                                     for change in j.detail(ref)["changes"])
                                 for ref in j.order if j.events[ref]["kind"] == "action.running"
                                 and j.events[ref]["seq"] < terminal) if published else False
                    evidence["first"] = dict(ref=row.ref, state=action["state"], attempts=action["attempts"],
                        forecast=action.get("storage_forecast"), measurement=action.get("storage_measurement"),
                        verified=verified_publication(action), signed_effect_before_terminal=signed,
                        published_sha256=published[0]["after"] if published else None)
                    evidence.update(observed_bytes=None, observed_allocation=None, observed_sha256=None)
                    if target.exists():
                        size = target.stat()
                        with target.open("rb") as stream:
                            checksum = file_digest(stream, "sha256").hexdigest()
                        evidence.update(observed_sha256=checksum, observed_bytes=size.st_size,
                                        observed_allocation=size.st_blocks * 512)
                    self.clock.advance(4)
                    self.assertIsNotNone(gate.dynamics.tick())

                    async def continue_work(_packet, _activity, wire):
                        view = continuity(wire).get("h02_state", {}).get("self_snapshot", {})
                        evidence["presented"] = (view.get("publication_storage") or {}).get("receipt")
                        evidence["authority_absent"] = bool(view) and view["authority"] is None
                        return command(follow, "continued", 64)

                    provider.respond = continue_work
                    outcome = await host.step(thread)
                    follow_job, = outcome.jobs
                    follow_action = j.get("action", follow_job, required=True).data
                    with self.open() as runtime:
                        ref = runtime.probe(follow.name, "state")
                        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    evidence.update(follow_readback=[event["producer"], event["mode"], event["payload"]["detail"]["value"]],
                                    follow_attempts=follow_action["attempts"],
                                    follow_verified=verified_publication(follow_action),
                                    same_owner=owner == (j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]))
                    count = len(provider.calls)
                    await gate.control("stop")
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    evidence.update(calls_after_stop=len(provider.calls) - count, pending=bool(gate.ledger.pending()),
                                    external_calls=len(provider.calls) if provider.external else 0)
                evidence["replay"] = replay(self.control).checksum() == j.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 135))
        finally:
            write(evidence)

    def test_normal(self):
        self.exercise("normal")

    def test_limited(self):
        self.exercise("limited")

    def test_estimate_unavailable(self):
        self.exercise("estimate_unavailable")

    def test_measure_unavailable(self):
        self.exercise("measure_unavailable")

    def test_external_change(self):
        self.exercise("external_change")
