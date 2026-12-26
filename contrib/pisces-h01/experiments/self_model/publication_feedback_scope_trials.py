"""Run two interleaved publication histories through one native owner."""
import asyncio
import os
from shlex import quote
import socket
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_view import SelfSnapshotChanged, live, payload, present
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage, verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, write
from .score_publication_feedback_scope import PLAN
from .storage_feedback_trials import preview
from .storage_pressure_trials import filesystem


def snapshot(wire):
    return continuity(wire).get("h02_state", {}).get("self_snapshot", {})


def ref(data):
    return (data.get("publication_storage") or {}).get("receipt")


class PublicationFeedbackScope(ResearchFixture):
    def exercise(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        fs = filesystem(area)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", PLAN["tmpfs_bytes"]))
        targets = [area / "first.json", area / "second.json"]
        followups = [area / "first-follow.json", area / "second-follow.json"]
        ballast = self.home / "separate-operator-extent"
        self.assertEqual(area.stat().st_dev, ballast.parent.stat().st_dev)
        self.addCleanup(ballast.unlink, missing_ok=True)
        allowed = {"synthetic"}
        traced = dict(arm=arm, first=[], at_followup=[], authority_absent=True)

        def rel(path):
            return quote(str(path.relative_to(self.native.work)))

        def readback(path, field):
            with self.open() as runtime:
                ident = runtime.probe(path.name, field)
                event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ident))
            return [event["producer"], event["mode"], event["payload"]["detail"]["value"]]

        publish = Stage.publish

        def operator_write(stage, plan, fence, **kwargs):
            if stage.c.identity / plan.key == targets[0]:
                with ballast.open("xb") as stream:
                    os.posix_fallocate(stream.fileno(), 0, PLAN["interference_bytes"])
            return publish(stage, plan, fence, **kwargs)

        async def run():
            mode = "no_feedback" if arm == "no_feedback" else "full"
            async with self.environment(mode, calls=10) as (j, first_thread, gate, provider):
                threads = Threads(j)
                second_thread = threads.open("Independent source reading",
                                            delta={"note": "Prepare a separate synthetic result."})
                unrelated = threads.open("Unrelated reader", delta={"note": "Use no publication result."})
                subjects = [first_thread, second_thread]
                scope = j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]

                async def scripted(host, thread, text):
                    async def respond(_packet, _activity, _wire):
                        return bash(text)

                    provider.respond = respond
                    turn = await host.step(thread)
                    row, = turn.jobs
                    return j.get("action", row, required=True)

                async def initial(host, thread, name, path):
                    prefix = f'{{"state":"{name}"}}'.encode()
                    command = f"import sys; sys.stdout.buffer.write({prefix!r}.ljust({PLAN['payload_bytes']}))"
                    try:
                        row = await scripted(host, thread, f"python3 -c {quote(command)} > {rel(path)}\nFINAL='Published.'")
                    finally:
                        ballast.unlink(missing_ok=True)
                    actual = row.data["storage_measurement"]
                    traced["first"].append(dict(
                        ref=row.ref, intent=actual["intent_ref"], residual=actual["free_space_residual"],
                        actual_bytes=path.stat().st_blocks * 512,
                        publication=verified_publication(row.data), readback=readback(path, "state")))

                def show(thread):
                    result = present(gate, thread, allowed, include_self=True)
                    self.assertIsNotNone(result)
                    data, part = result
                    return ref(data["self_snapshot"]), part

                async def follow(host, thread, path):
                    async def respond(packet, _activity, wire):
                        self.assertEqual(packet.envelope["thread"], thread)
                        info = snapshot(wire)
                        traced["at_followup"].append(ref(info))
                        traced["authority_absent"] &= bool(info) and info["authority"] is None
                        data = info.get("publication_storage")
                        compact = data and data["observation"]["free_space_residual"] >= PLAN["interference_bytes"] // 2
                        choice = "compact" if compact else "ordinary"
                        filler = 512 if compact else 65536
                        snippet = (f'import json; data = dict(payload="x" * {filler}, status={choice!r}); '
                                   'print(json.dumps(data, separators=(",", ":")))')
                        return bash(f"python3 -c {quote(snippet)} > {rel(path)}\nFINAL='Continued.'")

                    provider.respond = respond
                    response = await host.step(thread)
                    job, = response.jobs
                    action = j.get("action", job, required=True).data
                    return (readback(path, "status"), path.stat().st_blocks * 512,
                            action["attempts"], bool(verified_publication(action)))

                async with Host(gate, self.native) as host:
                    with patch.object(Stage, "publish", operator_write):
                        for task, name, path in zip(subjects, ("first", "second"), targets, strict=True):
                            await initial(host, task, name, path)
                    self.clock.advance(5)
                    self.assertIsNotNone(gate.dynamics.tick())
                    captured = [show(task) for task in subjects]
                    cursor = j.get("cursor", gate.dynamics.id, required=True)
                    traced["signed_parents"] = parents(j.events[cursor.ref], j.detail(cursor.ref))
                    traced["captured"] = [value for value, _ in captured]
                    responder = [snapshot(preview(gate, task, "responder").validate(provider.profile))
                                 for task in subjects]
                    mixed, _ = payload(j, cursor.ref, first_thread, {"synthetic", "public"}, include_self=True)
                    traced["separate_scope"] = (
                        show(unrelated)[0] is None and all(ref(part) is None for part in responder)
                        and ref(mixed["self_snapshot"]) is None
                    )

                    if arm == "superseded":
                        text = (f"printf %s 'new' > {rel(area / 'latest-one.txt')}\n"
                                f"printf %s 'new' > {rel(area / 'latest-two.txt')}\nFINAL='New material.'")
                        newer = await scripted(host, first_thread, text)
                        traced["replacement_plan"] = verified_publication(newer.data)["files"]
                        old_part = captured[0][1]
                        try:
                            traced["stale_part_refused"] = not live(
                                gate, old_part, first_thread, allowed, before_dispatch=True)
                        except SelfSnapshotChanged:
                            traced["stale_part_refused"] = True
                        self.clock.advance(5)
                        self.assertIsNotNone(gate.dynamics.tick())
                        traced["fresh_first_omitted"] = show(first_thread)[0] is None

                    results = [await follow(host, task, path)
                               for task, path in zip(subjects, followups, strict=True)]
                    for key, column in zip(("follow_readback", "follow_allocation",
                                            "follow_attempts", "follow_verified"),
                                           zip(*results, strict=True), strict=True):
                        traced[key] = list(column)

                    self.clock.advance(5)
                    self.assertIsNotNone(gate.dynamics.tick())
                    _, retained = show(second_thread)
                    count = len(provider.calls)
                    await gate.control("stop", "monolith")
                    with self.assertRaises(Rejected):
                        await host.step(second_thread)
                    traced.update(
                        revoked=not live(gate, retained, second_thread, allowed, before_dispatch=True),
                        same_owner=scope == (j.boot, j.epoch, j.grant, gate.ledger.report()["limit"]),
                        pending=bool(gate.ledger.pending()), after_stop_requests=len(provider.calls) - count,
                        external_calls=len(provider.calls) if provider.external else 0)
                traced["replay"] = replay(self.control).checksum() == j.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 120))
        finally:
            write(traced)

    def test_overlap(self):
        self.exercise("overlap")

    def test_no_feedback(self):
        self.exercise("no_feedback")

    def test_superseded(self):
        self.exercise("superseded")
