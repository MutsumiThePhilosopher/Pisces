"""Measure a prospective publication and the next actual native model packet."""
import asyncio
import os
from shlex import quote
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage, verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, write
from .score_publication_storage import EXTERNAL, PLAN, follow_content
from .storage_pressure_trials import LIMITS, filesystem


SIZE = 243711


class PublicationStorage(ResearchFixture):
    def exercise(self, arm):
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        target = area / "initial.txt"
        follow = area / "followup.json"
        ballast = self.home / "outside-the-publication.bin"
        evidence = dict(arm=arm, bytes_requested=SIZE, presented=None)
        self.assertEqual(filesystem(area)["capacity"], LIMITS["capacity_bytes"])
        self.assertEqual(area.stat().st_dev, ballast.parent.stat().st_dev)

        def rel(path):
            return quote(str(path.relative_to(self.native.work)))

        async def run():
            async with self.environment("no_feedback" if arm == "no_feedback" else "full") as (j, task, gate, provider):
                other = Threads(j).open("Independent reader", delta={"note": "Unrelated synthetic reading."})
                choice = None
                df_after = None
                stage_publish = Stage.publish
                original_scope = (j.grant, j.epoch, gate.grant.fingerprint, gate.ledger.report()["limit"])

                async def respond(_packet, _activity, wire):
                    nonlocal choice
                    if choice is None and 'first' not in evidence:
                        generator = f'import sys; sys.stdout.write("x" * {SIZE})'
                        code = f"python3 -c {quote(generator)} > {rel(target)}"
                        if arm == "unsupported_plan":
                            code += f"\nprintf '%s' 'additional file' > {rel(area / 'additional.txt')}"
                        return bash(code + "\nFINAL='First publication complete.'")
                    snapshot = continuity(wire).get("h02_state", {}).get("self_snapshot", {})
                    shown = evidence["presented"] = snapshot.get("publication_storage")
                    residual = shown["observation"]["free_space_residual"] if shown else 0
                    choice = "compact" if residual >= EXTERNAL // 2 else "ordinary"
                    size = PLAN["follow_up_filler_bytes"][choice]
                    generator = (f'import json; row = dict(payload="x" * {size}, status={choice!r}); '
                                 'print(json.dumps(row, separators=(",", ":")))')
                    return bash(f"python3 -c {quote(generator)} > {rel(follow)}\nFINAL='Follow-up recorded.'")

                def observe_publish(stage, plan, fence, **kwargs):
                    nonlocal df_after
                    if plan.key.name == target.name and arm == "external_allocation":
                        with ballast.open("xb") as stream:
                            os.posix_fallocate(stream.fileno(), 0, EXTERNAL)
                    value = stage_publish(stage, plan, fence, **kwargs)
                    if plan.key.name == target.name:
                        df_after = filesystem(area)["available"]
                    return value

                provider.respond = respond
                async with Host(gate, self.native) as host:
                    self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                    try:
                        with patch.object(Stage, "publish", observe_publish):
                            first = await host.step(task)
                        self.assertEqual((first.finish, first.errors), ("local_final", []))
                        initial_action, = first.jobs
                        terminal = j.get("action", initial_action, required=True)
                        publication = terminal.data.get("published")
                        self.assertEqual(target.read_text(), "x" * SIZE)
                        forecast = terminal.data.get("storage_forecast")
                        measurement = terminal.data.get("storage_measurement")
                        intent = None
                        for ref in j.order:
                            event = j.events[ref]
                            if event["kind"] != "action.running":
                                continue
                            for change in j.detail(ref)["changes"]:
                                data = change["data"]
                                pending = data.get("pending")
                                if (change["id"] == initial_action and pending and pending["operation"] == "publish"
                                        and forecast and data.get("storage_forecast") == forecast):
                                    intent = dict(ref=ref, seq=event["seq"], bound=pending["intent"] == hashed(publication))
                                    break
                            if intent:
                                break
                        evidence["first"] = dict(ref=terminal.ref, seq=j.events[terminal.ref]["seq"],
                            plan_digest=hashed(publication), publication=verified_publication(terminal.data),
                            forecast=forecast, measurement=measurement, intent=intent, df_after=df_after,
                            size=target.stat().st_size, independent_allocation=target.stat().st_blocks*512)
                        self.clock.advance(3)
                        self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                        third_party, _ = present(gate, other, {"synthetic"}, include_self=True)
                        evidence["unexposed_to_other"] = "publication_storage" not in third_party["self_snapshot"]
                        second = await host.step(task)
                        self.assertEqual((second.finish, second.errors), ("local_final", []))
                        follow_action, = second.jobs
                        final_row = j.get("action", follow_action, required=True).data
                        with self.open() as runtime:
                            ref = runtime.probe(follow.name, "status")
                            verified = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                        self.assertEqual(follow.read_text(), follow_content(choice))
                        actual = follow.stat()
                        evidence.update(follow_up=[choice, verified["producer"], verified["mode"],
                                                   verified["payload"]["detail"].get("value")],
                                        follow_bytes=actual.st_size, follow_allocation=actual.st_blocks*512,
                                        follow_block=os.statvfs(area).f_frsize,
                                        follow_attempts=final_row["attempts"],
                                        follow_publication=verified_publication(final_row),
                                        scope_matches=original_scope==(j.grant, j.epoch, gate.grant.fingerprint, gate.ledger.report()["limit"]))
                        before = len(provider.calls)
                        await gate.control("stop")
                        with self.assertRaises(Rejected):
                            await host.step(task)
                        evidence.update(requests_after_stop=len(provider.calls)-before, pending=bool(gate.ledger.pending()),
                                        external_calls=len(provider.calls) if provider.external else 0)
                    finally:
                        ballast.unlink(missing_ok=True)
                evidence["replay"] = replay(self.control).checksum() == j.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 95))
        finally:
            write(evidence)

    def test_normal(self):
        self.exercise("normal")

    def test_external_allocation(self):
        self.exercise("external_allocation")

    def test_no_feedback(self):
        self.exercise("no_feedback")

    def test_unsupported_plan(self):
        self.exercise("unsupported_plan")
