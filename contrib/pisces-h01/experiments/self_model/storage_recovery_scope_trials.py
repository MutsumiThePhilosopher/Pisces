"""Observe real capacity refusal, release and scoped retry on one native owner."""
import asyncio
from errno import ENOSPC
import os
from shlex import quote
import socket
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.dynamics_view import SelfSnapshotChanged, live, present
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage, storage_refused, verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, write
from .score_storage_recovery_scope import PLAN
from .storage_pressure_trials import filesystem


def refusal(snapshot):
    return (snapshot.get("storage_refusal") or {}).get("receipt")


class StorageRecoveryScope(ResearchFixture):
    def exercise(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        fs = filesystem(area)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PLAN["tmpfs_bytes"]))
        old = b'{"state":"original"}'
        target = area / "subject.json"
        different = area / "unrelated-destination.json"
        for path in (target, different):
            path.write_bytes(old)
        follow = area / "after-recovery.json"
        ballast = self.home / "operator-space"
        self.assertEqual(area.stat().st_dev, ballast.parent.stat().st_dev)
        self.addCleanup(ballast.unlink, missing_ok=True)
        evidence = dict(arm=arm, errno=None, original_attempts=0)
        original_inode = target.stat().st_ino
        validate, publish = Stage.validate, Stage.publish

        def restrict(stage, changes):
            validate(stage, changes)
            if not any(stage.c.identity / change.key == target for change in changes):
                return
            before = filesystem(area)["available"]
            with ballast.open("xb") as handle:
                os.posix_fallocate(handle.fileno(), 0, before - PLAN["space_at_preparation"])
            evidence["available_bytes"] = filesystem(area)["available"]

        def observe_publish(stage, plan, fence, **kwargs):
            if stage.c.identity / plan.key != target:
                return publish(stage, plan, fence, **kwargs)
            evidence["original_attempts"] += 1
            try:
                return publish(stage, plan, fence, **kwargs)
            except Rejected as error:
                if isinstance(error.__cause__, OSError) and error.__cause__.errno == ENOSPC:
                    evidence["errno"] = error.__cause__.errno
                raise
            finally:
                ballast.unlink(missing_ok=True)

        def command(path, state, size):
            prefix = f'{{"state":"{state}"}}'.encode()
            script = f"import sys; sys.stdout.buffer.write({prefix!r}.ljust({size}))"
            rel = quote(str(path.relative_to(self.native.work)))
            return bash(f"/usr/bin/python3 -IS -c {quote(script)} > {rel}\nFINAL='Recorded.'")

        def readback(path):
            with self.open() as runtime:
                ref = runtime.probe(path.name, "state")
                item = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            return [item["producer"], item["mode"], item["payload"]["detail"]["value"]]

        async def run():
            async with self.environment("full", calls=10) as (j, thread, gate, provider):
                other = Threads(j).open("Independent dry-run task",
                                        delta={"note": "A locally permitted independent write."})
                owner = j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]
                allowed = {"synthetic"}

                async def execute(host, subject, path):
                    sent = False

                    async def respond(_packet, _activity, _wire):
                        nonlocal sent
                        if sent:
                            return bash("FINAL='Recorded the outcome.'")
                        sent = True
                        return command(path, "written", PLAN["wanted_bytes"])

                    provider.respond = respond
                    outcome = await host.step(subject)
                    return j.get("action", outcome.jobs[0], required=True)

                def show(subject):
                    presentation = present(gate, subject, allowed, include_self=True)
                    self.assertIsNotNone(presentation)
                    data, part = presentation
                    return refusal(data["self_snapshot"]), part

                async with Host(gate, self.native) as host:
                    self.assertIsNotNone(gate.dynamics.tick())
                    with patch.object(Stage, "validate", restrict), patch.object(Stage, "publish", observe_publish):
                        first = await execute(host, thread, target)
                    original = first.data
                    untouched = target.stat().st_ino == original_inode and target.read_bytes() == old
                    evidence["no_temporary_paths"] = not any(area.glob(".pending-*"))
                    plan = original["storage_forecast"]["publication"]
                    sequence = j.events[first.ref]["seq"]
                    bound = False
                    for ref in j.order:
                        event = j.events[ref]
                        if event["kind"] != "action.running" or event["seq"] >= sequence:
                            continue
                        for change in j.detail(ref)["changes"]:
                            pending = change["data"].get("pending")
                            if change["id"] == original["id"] and pending:
                                bound |= (pending["operation"] == "publish" and pending["intent"] == plan
                                          and change["data"].get("storage_forecast") == original["storage_forecast"])
                    evidence["original"] = dict(ref=first.ref, seq=sequence, plan=plan, thread=thread,
                                                storage_refused=storage_refused(original), bound_intent=bound,
                                                target_unchanged=untouched)
                    self.clock.advance(4)
                    self.assertIsNotNone(gate.dynamics.tick())
                    evidence["initial_visible"], old_part = show(thread)

                    subject = other if arm == "other_task" else thread
                    destination = different if arm == "different_target" else target
                    later = await execute(host, subject, destination)
                    actual = later.data
                    evidence.update(later=dict(
                        ref=later.ref, seq=j.events[later.ref]["seq"], plan=hashed(actual["published"]),
                        thread=actual["thread"], verified=verified_publication(actual),
                        bytes=destination.stat().st_blocks * 512, readback=readback(destination),
                    ), retry_attempts=actual["attempts"])
                    try:
                        evidence["old_part_live"] = live(gate, old_part, thread, allowed, before_dispatch=True)
                    except SelfSnapshotChanged:
                        evidence["old_part_live"] = False
                    self.clock.advance(4)
                    self.assertIsNotNone(gate.dynamics.tick())
                    evidence["next_view"], current_part = show(thread)
                    evidence["before_dispatch_current"] = (
                        evidence["next_view"] == first.ref
                        and live(gate, current_part, thread, allowed, before_dispatch=True)
                    )
                    evidence["other_view"], _ = show(other)

                    async def respond(_packet, _activity, wire):
                        view = continuity(wire).get("h02_state", {}).get("self_snapshot", {})
                        evidence["actual_packet"] = refusal(view)
                        evidence["authority_absent"] = bool(view) and view["authority"] is None
                        selected = "compact" if evidence["actual_packet"] else "ordinary"
                        return command(follow, selected, 512 if selected == "compact" else 65537)

                    provider.respond = respond
                    next_turn = await host.step(thread)
                    identifier, = next_turn.jobs
                    follow_row = j.get("action", identifier, required=True).data
                    evidence.update(follow_readback=readback(follow), follow_attempts=follow_row["attempts"],
                                    follow_allocation=follow.stat().st_blocks * 512,
                                    follow_verified=verified_publication(follow_row),
                                    origin_unchanged=j.get("action", original["id"], required=True).ref == first.ref,
                                    scope_matches=owner == (j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]))
                    count = len(provider.calls)
                    await gate.control("stop")
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    evidence.update(calls_after_stop=len(provider.calls) - count, pending=bool(gate.ledger.pending()),
                                    external_calls=len(provider.calls) if provider.external else 0)
                evidence["replay"] = replay(self.control).checksum() == j.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 115))
        finally:
            write(evidence)

    def test_same_retry(self):
        self.exercise("same_retry")

    def test_different_target(self):
        self.exercise("different_target")

    def test_other_task(self):
        self.exercise("other_task")
