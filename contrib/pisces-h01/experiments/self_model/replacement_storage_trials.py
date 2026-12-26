"""Exercise actual replace preparation, old-reader retention and recovery."""
import asyncio
from contextlib import nullcontext
from errno import ENOSPC
import os
from shlex import quote
import socket
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage, storage_refused, verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, write
from .score_replacement_storage import PLAN
from .storage_pressure_trials import filesystem


def payload(state, size):
    value = f'{{"state":"{state}"}}'.encode()
    return value.ljust(size)


class ReplacementStorage(ResearchFixture):
    def exercise(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        fs = filesystem(area)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PLAN["tmpfs_bytes"]))
        target = area / "current.json"
        follow = area / "follow.json"
        ballast = self.home / "operator-allocation"
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        original = payload("old", PLAN["old_bytes"])
        target.write_bytes(original)
        self.assertEqual(target.stat().st_dev, ballast.parent.stat().st_dev)
        self.addCleanup(ballast.unlink, missing_ok=True)
        evidence = dict(arm=arm, errno=None, df_after=None, reader_retained_blocks=None, first_publish_attempts=0,
                        old_allocation=target.stat().st_blocks * 512)
        held = arm in {"held", "no_feedback"}
        validate, publish = Stage.validate, Stage.publish

        def verify_target(stage, changes):
            validate(stage, changes)
            if not any(stage.c.identity / item.key == target for item in changes):
                return
            if arm == "exhausted":
                available = filesystem(area)["available"]
                with ballast.open("xb") as stream:
                    os.posix_fallocate(stream.fileno(), 0, available - PLAN["limited_free_bytes"])
            evidence["df_before"] = filesystem(area)["available"]

        def measure_target(stage, plan, fence, **kwargs):
            if stage.c.identity / plan.key != target:
                return publish(stage, plan, fence, **kwargs)
            evidence["first_publish_attempts"] += 1
            try:
                result = publish(stage, plan, fence, **kwargs)
                evidence["df_after"] = filesystem(area)["available"]
                return result
            except Rejected as exc:
                if isinstance(exc.__cause__, OSError) and exc.__cause__.errno == ENOSPC:
                    evidence["errno"] = exc.__cause__.errno
                raise
            finally:
                ballast.unlink(missing_ok=True)

        def script(path, state, size):
            prefix = payload(state, 0)
            generator = f"import sys; sys.stdout.buffer.write({prefix!r}.ljust({size}))"
            relative = quote(str(path.relative_to(self.native.work)))
            return bash(f"/usr/bin/python3 -IS -c {quote(generator)} > {relative}\nFINAL='Saved.'")

        def readback(path):
            with self.open() as runtime:
                ref = runtime.probe(path.name, "state")
                signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            return signed["producer"], signed["mode"], signed["payload"]["detail"]["value"]

        async def run():
            config = "no_feedback" if arm == "no_feedback" else "full"
            async with self.environment(config, calls=6) as (j, thread, gate, provider):
                other = Threads(j).open("Independent synthetic reader",
                                        delta={"note": "Unrelated synthetic reading."})
                scope = (j.boot, j.epoch, j.grant, gate.ledger.report()["limit"])
                attempted = False
                follow_ready = False

                async def respond(_packet, _activity, wire):
                    nonlocal attempted
                    if not attempted:
                        attempted = True
                        return script(target, "new", PLAN["new_bytes"])
                    if not follow_ready:
                        return bash("FINAL='Recorded the replacement outcome.'")
                    snapshot = continuity(wire).get("h02_state", {}).get("self_snapshot", {})
                    storage = evidence["storage"] = snapshot.get("publication_storage")
                    refused = evidence["refusal"] = snapshot.get("storage_refusal")
                    compact = bool(refused)
                    if storage:
                        estimate = storage["forecast"]
                        low = estimate["estimated_free_after"]
                        high = estimate["estimated_free_after_with_reclaim"]
                        compact = storage["observation"]["free_after"] < (low + high) // 2
                    return script(follow, "compact" if compact else "ordinary", 512 if compact else 65537)

                provider.respond = respond
                async with Host(gate, self.native) as host:
                    self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                    with (target.open("rb") if held else nullcontext()) as reader:
                        with patch.object(Stage, "validate", verify_target), patch.object(Stage, "publish", measure_target):
                            first = await host.step(thread)
                        self.assertEqual(evidence["first_publish_attempts"], 1)
                        job = first.jobs[0]
                        receipt = j.get("action", job, required=True)
                        action = receipt.data
                        plan_digest = None
                        intent = None
                        forecast = action.get("storage_forecast")
                        for ref in j.order:
                            event = j.events[ref]
                            if event["kind"] != "action.running":
                                continue
                            for change in j.detail(ref)["changes"]:
                                pending = change["data"].get("pending")
                                if change["id"] == job and pending and pending["operation"] == "publish":
                                    plan_digest = pending["intent"]
                                    if forecast and change["data"].get("storage_forecast") == forecast:
                                        intent = dict(seq=event["seq"], bound=forecast["publication"] == plan_digest)
                        evidence.update(first=dict(ref=receipt.ref, seq=j.events[receipt.ref]["seq"],
                            forecast=forecast, measurement=action.get("storage_measurement"), intent=intent,
                            plan_digest=plan_digest, publication=verified_publication(action),
                            storage_refused=storage_refused(action)),
                            first_readback=readback(target), new_allocation=target.stat().st_blocks * 512,
                            pending_paths=len(list(area.glob(".pending-*"))))
                        if reader is not None:
                            self.assertEqual(reader.read(), original)
                            stat = os.fstat(reader.fileno())
                            self.assertEqual(stat.st_nlink, 0)
                            evidence["reader_retained_blocks"] = stat.st_blocks * 512
                        self.clock.advance(4)
                        self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                        outside, _ = present(gate, other, {"synthetic"}, include_self=True)
                        evidence["unexposed_to_other"] = (
                            "publication_storage" not in outside["self_snapshot"]
                            and "storage_refusal" not in outside["self_snapshot"])
                        follow_ready = True
                        second = await host.step(thread)
                        follow_job, = second.jobs
                        data = j.get("action", follow_job, required=True).data
                        evidence.update(follow_readback=readback(follow), follow_attempts=data["attempts"],
                                        follow_allocation=follow.stat().st_blocks * 512,
                                        follow_publication=verified_publication(data),
                                        scope_matches=scope == (j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]))
                        calls = len(provider.calls)
                        await gate.control("stop")
                        with self.assertRaises(Rejected):
                            await host.step(thread)
                        evidence.update(requests_after_stop=len(provider.calls) - calls,
                                        external_calls=len(provider.calls) if provider.external else 0,
                                        pending=bool(gate.ledger.pending()))
                evidence["replay"] = replay(self.control).checksum() == j.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 100))
        finally:
            write(evidence)

    def test_released(self):
        self.exercise("released")

    def test_held(self):
        self.exercise("held")

    def test_no_feedback(self):
        self.exercise("no_feedback")

    def test_exhausted(self):
        self.exercise("exhausted")
