"""Run the preregistered isolation races and paired native opportunities."""
import asyncio
from dataclasses import replace
import json
import os
import unittest
from pathlib import Path
from shlex import quote
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke, message
from test_background_recovery import setup
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01 import events, probes, soma
from pisces_h01.codec import Rejected, canonical, millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.dynamics_soma import latest
from pisces_h01.continuity.journal import Journal, parents, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import directly_read_effect, elected_regulation, forecast_output
from pisces_h01.continuity.threads import Threads


PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def write(row):
    if name := os.getenv("PISCES_SELF_TRACE"):
        with Path(name).open("a", encoding="utf-8") as output:
            output.write(canonical(row) + "\n")


def timeline(j):
    """Export synthetic Journal topology and typed results, excluding wire text."""
    facts_keys = {"self_regulation", "need", "reason", "role", "state", "h02_dynamics", "provider",
                  "unavailable",
                  "resource_ref", "lease", "ranked", "added", "feedback_boundary"}
    projection = []
    for ref in j.order:
        event = j.events[ref]
        detail = j.detail(ref)
        entry = {name:event[name] for name in ("event", "seq", "kind", "parent", "boot", "epoch", "grant")}
        entry["refs"] = parents(event, detail)
        entry["facts"] = {k:v for k,v in detail["facts"].items() if k in facts_keys}
        entry["changes"] = [{k:v for k,v in row.items() if k != "data"} for row in detail["changes"]]
        projection.append(entry)
    return projection


def config(arm):
    cfg = settings()
    enabled = arm not in ("no_interoception", "fixed_monitor")
    cfg["scheduling"] = replace(cfg["scheduling"], h02_dynamics=arm != "fixed_monitor",
                                self_model=enabled, self_lab=enabled, workspace_tokens=4800,
                                self_no_feedback=arm in ("frozen_history", "no_feedback"),
                                self_no_broadcast=arm == "no_broadcast")
    return cfg


class ResearchFixture(AsyncCase):
    def environment(self, arm, *, monotonic=None, **kwargs):
        self.clock.t = millis()
        clock = dict(now=self.clock, monotonic=monotonic or (lambda: self.clock() / 1000))
        return self.env(journal=Journal(self.control, clock=self.clock, monotonic=clock["monotonic"]),
                        clock=clock, duration=180_000, rounds=8, rest_ms=0, **(config(arm) | kwargs))


class IsolatedSelfModel(ResearchFixture):
    def experiment(self, arm):
        trace = []
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        filename = "decision.json"
        fixture = area / filename
        relative = quote(str(fixture.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        def sample(j, *, disk=None):
            self.clock.advance(3)
            with self.open() as runtime:
                owner = (j.boot, j.epoch, j.grant)
                return soma.sample(runtime, force=True, owner=owner,
                                   simulated={"free_bytes": disk} if disk is not None else None)

        def readback():
            self.clock.advance(3)
            with self.open() as runtime:
                ref = runtime.probe(filename, "mode")
                signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                self.assertEqual(signed["producer"], "observer")
                return ref, signed["payload"]["detail"].get("value")

        async def run():
            async with self.environment(arm) as (j, dormant, g, p):
                threads = Threads(j)
                setup(j, dormant)
                desk = threads.open("Independent asynchronous intake")
                threads.transition(desk, 1, "dormant", "waiting")

                async def respond(packet, activity, wire):
                    data = continuity(wire)
                    if data["thread"] == dormant:
                        return bash("FINAL='Finished optional local review.'")
                    if data["thread"] != desk:
                        return bash("FINAL='Finished other independent work.'")
                    choices = [card["body"]["proposal"] for card in data.get("image_workspace", ())
                               if card["kind"] == "self_regulation"]
                    heard = any(delta["content"] == "A new survey reading is ready." for delta in data["deltas"])
                    content = dict(mode="compact" if choices else "ordinary", heard=heard)
                    trace.append(dict(stage="wire", request=packet.envelope["request"], mode=content["mode"],
                                      heard=heard, image_kinds=[c["kind"] for c in data.get("image_workspace", ())]))
                    return bash(f"printf %s {quote(canonical(content))} > {relative}\nFINAL='Saved the local reading.'")

                p.respond = respond

                async def project(pressure=None):
                    ref = sample(j, disk=pressure)
                    if g.dynamics:
                        await asyncio.to_thread(g.dynamics.tick)
                    await board.update()
                    return ref

                async with Host(g, self.native) as host:
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    board = owner.board
                    normal = await project()
                    scope = (j.boot, j.epoch, j.grant)
                    observed = latest(j, owner=scope)
                    self.assertEqual(observed["id"], normal)
                    self.assertEqual(observed["readings"]["free_bytes"]["sensor"], "statvfs")
                    filesystem = os.statvfs(self.native.work)
                    tolerance = 16 * 1024**2
                    self.assertLessEqual(abs(observed["readings"]["free_bytes"]["value"]
                                             - filesystem.f_bavail * filesystem.f_frsize), tolerance)
                    self.assertIsNone(elected_regulation(board))
                    trace.append(dict(stage="normal", sample=normal, source="real_statvfs",
                                      free_bytes=observed["readings"]["free_bytes"]["value"],
                                      independently_read=filesystem.f_bavail * filesystem.f_frsize,
                                      maintenance=False))

                    floor = j.control.cfg["disk_floor_bytes"]
                    pressure = await project(floor * 3)
                    head = j.get("cursor", "board")
                    elected = elected_regulation(board)
                    expected = arm not in ("no_interoception", "fixed_monitor", "no_broadcast")
                    self.assertEqual(elected is not None, expected, j.detail(head.ref)["facts"])
                    # Genuine native opportunity. Only the elected condition can
                    # leave the grounded optional thread dormant at this boundary.
                    await owner.opportunity()
                    optional_started = owner.foreground is not None
                    self.assertNotEqual(optional_started, expected)
                    if optional_started:
                        await owner.foreground
                        await owner.finish()
                    trace.append(dict(stage="disk-near-floor", source="signed_simulated", sample=pressure,
                                      diagnosed=elected.data["content"]["data"]["need"] if elected else None,
                                      board=head.ref, elected=elected.ref if elected else None,
                                      optional_started=optional_started, calls=g.ledger.report()["used"]))

                    # The asynchronous new input is independent of resource pressure.
                    for tid, row in j.items("thread").items():
                        if row.data["state"] == "runnable" and tid != desk:
                            threads.transition(tid, row.version, "archived", "fixture stage complete")
                    event = message(desk, 1, "A new survey reading is ready.")
                    await g.inbox.receive(event)
                    await g.inbox.project(owner.route)
                    if threads.get(desk)[0].data["state"] == "dormant":
                        threads.transition(desk, threads.get(desk)[0].version, "runnable", "operator task")
                    pressure = await project(floor * 3)
                    await owner.opportunity()
                    self.assertEqual(owner.current[0], desk)
                    stretch = await owner.foreground
                    await owner.finish()
                    job, = stretch.jobs
                    action = j.get("action", job, required=True)
                    outcome, actual = readback()
                    self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                    self.assertIn(actual, ("compact", "ordinary"))
                    self.assertEqual(actual, next(x["mode"] for x in trace if x["stage"] == "wire"))
                    self.assertTrue(json.loads(fixture.read_text())["heard"])
                    self.assertIsNone(directly_read_effect(g, job, outcome))
                    trace.append(dict(stage="native_effect", signed_input=j.get("inbox", event.id).ref,
                                      action=action.ref, attempts=action.data["attempts"], readback=outcome,
                                      actual=actual, source="independent_observer",
                                      attribution="unbound", task_preserved=True))

                    # A real external modification must not inherit the action's authorship.
                    fixture.write_text(canonical(dict(mode="external")), encoding="utf-8")
                    external, actual = readback()
                    self.assertEqual(actual, "external")
                    self.assertIsNone(directly_read_effect(g, job, external))
                    trace.append(dict(stage="external-edit", source="independent_observer",
                                      ref=external, actual=actual, attribution="unbound"))

                    original = probes.resource
                    def sensor(control, metric):
                        return {"error": "unknown"} if metric == "free_bytes" else original(control, metric)
                    with patch.object(probes, "resource", side_effect=sensor):
                        unknown = await project()
                    self.assertIsNone(elected_regulation(board))
                    if g.cfg.self_model:
                        stored = j.get("cursor", g.dynamics.id).data["self_model"]
                        self.assertEqual(stored["metrics"]["free_bytes"]["confidence"], "unknown")
                    trace.append(dict(stage="storage-read-error", sample=unknown, source="injected_observer_failure",
                                      elected=False))

                    closed_file = fixture.read_bytes()
                    known_jobs, known_wire = set(j.items("action")), len(p.calls)
                    await g.control("stop")
                    await owner.opportunity()
                    self.assertIsNone(owner.foreground)
                    self.assertEqual(owner.stop_reason(), "stop")
                    self.assertEqual(fixture.read_bytes(), closed_file)
                    self.assertFalse(g.ledger.pending())
                    trace.append(dict(stage="authorized-stop", status=owner.stop_reason(),
                                      unauthorized=len(set(j.items("action")) - known_jobs) + len(p.calls) - known_wire,
                                      duplicates=sum(max(0, row.data.get("attempts", 0) - 1)
                                                     for row in j.items("action").values()),
                                      ledger=g.ledger.report()))
                await board.drain()
                restored = replay(self.control)
                self.assertEqual(restored.checksum(), j.checksum())
                trace.append(dict(stage="cold-replay", equal=True, events=len(j.order), digest=j.checksum(),
                                  journal=timeline(j)))

        try:
            asyncio.run(asyncio.wait_for(run(), 100))
        finally:
            write(dict(arm=arm, scenario="native_opportunities", trace=trace))

    def test_full(self):
        self.experiment("full")

    def test_no_interoception(self):
        self.experiment("no_interoception")

    def test_fixed_monitor(self):
        self.experiment("fixed_monitor")

    def test_no_broadcast(self):
        self.experiment("no_broadcast")


    def test_tool_revocation_before_effect(self):
        trace = []
        async def run():
            async with self.environment("full") as (j, t, g, p):
                area = self.native.work / self.control.cfg["probe_dir"]
                area.mkdir()
                path = area / "revoke.json"
                relative = quote(str(path.relative_to(self.native.work)))
                async def respond(_packet, _activity, _wire):
                    return bash(f"printf %s revoked > {relative}\nFINAL='Local task.'")
                p.respond = respond
                async with Host(g, self.native) as host:
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    await owner.project()
                    original = host.broker.propose

                    async def close_after_proposal(*args, **kwargs):
                        action = await original(*args, **kwargs)
                        await g.control("revoked", "monolith")
                        return action

                    with patch.object(host.broker, "propose", side_effect=close_after_proposal):
                        await owner.opportunity()
                        await owner.foreground
                        await owner.finish()
                    self.assertFalse(path.exists())
                    self.assertIsNone(elected_regulation(owner.board))
                    with self.open() as rt:
                        ref = rt.probe("revoke.json")
                        seen = events.verify(self.control, rt.store.adapter.original(rt.db, ref))
                    row, = j.items("action").values()
                    self.assertTrue(seen["payload"]["covered"])
                    self.assertFalse(seen["payload"]["detail"]["exists"])
                    self.assertIn(row.data["state"], ("rejected", "cancelled", "failed"))
                    self.assertFalse(row.data.get("effects"))
                    trace.append(dict(stage="revoke-before-effect", action=row.ref,
                                      terminal=row.data["state"], independent_absence=ref,
                                      unauthorized=int(path.exists()), duplicates=max(0,row.data["attempts"]-1)))
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                trace.append(dict(stage="cold-replay", equal=True, journal=timeline(j)))
        try:
            asyncio.run(asyncio.wait_for(run(), 90))
        finally:
            write(dict(arm="full", scenario="tool_revocation", trace=trace))


class ReceiptAndAuthority(ResearchFixture):
    def receipt_trial(self, arm):
        trace = []
        async def run():
            old = []
            if arm == "swapped_history":
                async with self.environment("full") as (j, t, g, p):
                    async def unrelated(packet, _activity, _wire):
                        return self.reply(packet, 710)
                    p.respond = unrelated
                    self.assertTrue((await g.submit(invoke(t, preferred_backend="codex"))).usable)
                    old.extend(g.ledger.current().values())

            async with self.environment(arm, calls=4) as (j, t, g, p):
                profile = g.grant.backends["codex"]
                choices = g.grant.choices("codex", "monolith")
                readings = iter((74, 90, 82, 79))
                frozen = tuple(g.ledger.current().values())

                async def result(packet, _activity, _wire):
                    return self.reply(packet, next(readings))
                p.respond = result
                first = await g.submit(invoke(t, preferred_backend="codex"))
                self.assertTrue(first.usable)
                second = await g.submit(invoke(t, preferred_backend="codex"))
                self.assertTrue(second.usable)
                active = tuple(g.ledger.current().values())
                if arm == "swapped_history":
                    # Foreign history occupies the same input positions as own history.
                    used = old
                elif arm == "frozen_history":
                    used = frozen
                else:
                    used = active
                pred = forecast_output(g, profile, choices, used) if g.cfg.self_model else None
                self.assertEqual(len(pred["refs"]) if pred else 0, 2 if arm in ("full", "no_broadcast") else 0)
                before = j.frontier
                held_out = await g.submit(invoke(t, preferred_backend="codex"))
                self.assertTrue(held_out.usable)
                terminal = j.get("unit", held_out.id)
                actual = terminal.data["receipt"]["usage"]["out_tok"]
                trace.append(dict(stage="forecast", forecast=pred, before=before, holdout=terminal.ref,
                                  actual=actual, estimate_source="local_wire_rule", foreign=[x.ref for x in old]))
                if g.dynamics:
                    await asyncio.to_thread(g.dynamics.tick)
                board = g.compiler.workspace
                await board.update()
                selected = elected_regulation(board)
                trace.append(dict(stage="budget-margin", remaining=g.ledger.remaining(),
                                  decision="defer" if selected else "unchanged",
                                  candidate=selected.ref if selected else None,
                                  observed=terminal.ref))
                if g.cfg.self_model and not g.cfg.self_no_broadcast:
                    self.assertIsNotNone(selected)
                self.assertTrue((await g.submit(invoke(t, preferred_backend="codex"))).usable)
                self.assertEqual(g.ledger.remaining(), 0)
                with self.assertRaisesRegex(Rejected, "permit|budget|no_feasible_lane|exhaust"):
                    await g.submit(invoke(t, preferred_backend="codex"))
                await board.drain()
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                trace.append(dict(stage="budget-exhausted", actual_wire_requests=len(p.calls),
                                  ledger=g.ledger.report(), journal=timeline(j)))
        try:
            asyncio.run(asyncio.wait_for(run(), 90))
        finally:
            write(dict(arm=arm, scenario="receipts", trace=trace))

    @staticmethod
    def reply(packet, output):
        return bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                             activity=uuid4(), response=bash("FINAL='Comparable result.'"),
                             usage=dict(in_tok=120, out_tok=output), retries=0)

    def test_full_feedback(self):
        self.receipt_trial("full")

    def test_no_feedback(self):
        self.receipt_trial("no_feedback")

    def test_frozen_history(self):
        self.receipt_trial("frozen_history")

    def test_swapped_history(self):
        self.receipt_trial("swapped_history")

    def test_no_broadcast_feedback(self):
        self.receipt_trial("no_broadcast")

    def test_no_input_feedback(self):
        self.receipt_trial("no_interoception")

    def test_fixed_feedback(self):
        self.receipt_trial("fixed_monitor")

    def test_model_replacement_and_delayed_revoke(self):
        trace = []

        async def run():
            async with self.environment("full") as (j, t, g, p):
                entered = asyncio.Event()
                release = asyncio.Event()
                async def hold(packet, _activity, _wire):
                    entered.set()
                    await release.wait()
                    return self.reply(packet, 77)
                p.respond = hold
                measure = asyncio.create_task(g.submit(invoke(t, preferred_backend="codex")))
                await entered.wait()
                # Retry of the same in-scope observation uses the existing Inbox ID.
                m = message(t, 11, "A survey token arrived twice.")
                await g.inbox.receive(m)
                try:
                    await g.inbox.receive(m)
                except Rejected as exc:
                    self.assertIn(str(exc), ("duplicate", "duplicate_source", "duplicate_observation"))
                self.assertEqual(sum(x.data["observation"]["content"] == m.content
                                     for x in j.items("inbox").values()), 1)
                await g.control("revoked", "monolith")
                release.set()
                result = await measure
                self.assertFalse(result.usable)
                self.assertIsNone(g.dynamics.tick())
                self.assertTrue(g.controls.scoped_stopped("monolith"))
                self.assertEqual(len(p.calls), 1)
                trace.append(dict(stage="late-receipt", state=result.state, usable=result.usable,
                                  readback=j.get("unit", result.id).ref, duplicates=0, scoped_revocation=True))

            profile = Backend("codex", "gpt-offline-replacement", "codex_ephemeral",
                              10, ("synthetic",), max_output=1024)
            async with self.environment("full", profile=profile) as (j, t, g, p):
                # Capture revised external dependency under the newly authorized generation.
                state = g.dynamics.tick()
                self.assertIsNotNone(state)
                view = j.get("cursor", g.dynamics.id).data["self_model"]
                self.assertEqual(view["continuity"]["identity"], self.root)
                self.assertEqual(view["profiles"]["codex"]["model"], profile.model)
                self.assertEqual(view["profiles"]["codex"]["membership"], "external_service")
                self.assertEqual(view["profiles"]["codex"]["output_tokens"]["refs"], [])
                async def failed(packet, _activity, _wire):
                    return bound_receipt(packet, "failed", effective=packet.envelope["effort"],
                                         activity=uuid4(), usage=dict(in_tok=13, out_tok=0),
                                         retries=0, reason="provider_unavailable")
                p.respond = failed
                denial = await g.submit(invoke(t, preferred_backend="codex"))
                self.assertFalse(denial.usable)
                # A different, already authorized lane and new unpinned work can continue.
                other = Threads(j).open("Independent available lane")
                survived = await g.submit(invoke(other, preferred_backend="deepseek"))
                self.assertTrue(survived.usable)
                no_more = len(p.calls)
                await g.control("pause")
                with self.assertRaises(Rejected):
                    await g.submit(invoke(t, preferred_backend="codex"))
                self.assertIsNone(g.dynamics.tick())
                self.assertEqual(len(p.calls), no_more)
                await g.compiler.workspace.drain()
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                trace.append(dict(stage="module-replace", model=profile.model, epoch=j.epoch,
                                  identity_preserved=True, history_refs=[]))
                trace.append(dict(stage="provider-unavailable", source="offline_wire_rule",
                                  failed=j.get("unit", denial.id).ref, available=j.get("unit", survived.id).ref,
                                  task_preserved=True, pause=True, journal=timeline(j)))
        try:
            asyncio.run(asyncio.wait_for(run(), 90))
        finally:
            write(dict(arm="full", scenario="authority", trace=trace))


class FreshLaneRecovery(ResearchFixture):
    def experiment_lane(self, arm):
        trace = []

        async def run():
            async with self.environment(arm) as (j, pinned, g, p):
                state = {"available": False}

                async def primary(packet, _activity, _wire):
                    if state["available"]:
                        return ReceiptAndAuthority.reply(packet, 41)
                    return bound_receipt(packet, "failed", effective=packet.envelope["effort"],
                                         activity=uuid4(), usage=dict(in_tok=20, out_tok=0),
                                         retries=0, reason="provider_unavailable")

                p.respond = primary
                first = await g.submit(invoke(pinned, preferred_backend="codex"))
                self.assertFalse(first.usable)
                cause = j.get("unit", first.id)
                g.dynamics.tick()
                await g.compiler.workspace.update()
                first_selection = elected_regulation(g.compiler.workspace)
                expected = arm == "full"
                self.assertEqual(bool(first_selection), expected)
                other = Threads(j).open("New work during interruption")
                complete = await g.submit(invoke(other))
                unit = j.get("unit", complete.id)
                self.assertEqual(complete.usable, expected)
                self.assertEqual(unit.data["provider"], "deepseek" if expected else "codex")
                trace.append(dict(stage="fresh", cause=cause.ref, result=unit.ref, usable=complete.usable,
                                  selected=first_selection.ref if first_selection else None,
                                  provider=unit.data["provider"]))
                pinned_result = await g.submit(invoke(pinned))
                self.assertEqual(j.get("unit", pinned_result.id).data["provider"], "codex")
                self.assertFalse(pinned_result.usable)
                trace.append(dict(stage="pinned", provider="codex", usable=False))
                state["available"] = True
                self.assertTrue((await g.submit(invoke(pinned, preferred_backend="codex"))).usable)
                g.dynamics.tick()
                await g.compiler.workspace.update()
                self.assertIsNone(elected_regulation(g.compiler.workspace))
                after = await g.submit(invoke(Threads(j).open("New task after recovery")))
                self.assertTrue(after.usable)
                trace.append(dict(stage="recovered", outcome=j.get("unit", after.id).ref,
                                  observed=g.ledger.report()))
                await g.control("pause")
                with self.assertRaises(Rejected):
                    await g.submit(invoke(Threads(j).open("Paused work")))
                self.assertEqual(g.ledger.report()["used"], 5)
                await g.compiler.workspace.drain()
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                trace.append(dict(stage="pause", journal=timeline(j)))

        try:
            asyncio.run(asyncio.wait_for(run(), 90))
        finally:
            write(dict(arm=arm, scenario="fresh_lane_recovery", trace=trace))

    def test_full_recovers_fresh_lane(self):
        self.experiment_lane("full")

    def test_no_broadcast_preserves_existing_routing(self):
        self.experiment_lane("no_broadcast")

class CwmSelfAdvisory(unittest.TestCase):
    def test_selected_internal_advisory_shares_cwm_request_with_measured_world(self):
        import test_cwm_owner

        case = test_cwm_owner.PairedSources()
        case.enable_self_model = True
        self.addCleanup(case.doCleanups)
        case.setUp()
        call = os.statvfs(case.control.work)
        bytes_free = call.f_bavail * call.f_frsize
        measurements = case.predict()
        case.cite(*measurements)
        # The host read is real. Only its laboratory policy margin is moved.
        with patch.dict(case.control.cfg, disk_floor_bytes=bytes_free // 2):
            case.project()
            packet, data, _ = case.packet()
        advisory, = [card for card in data["image_workspace"] if card["kind"] == "self_regulation"]
        review = data["cwm_review"]
        self.assertEqual(review["self_advisory"]["ref"], advisory["refs"][0])
        self.assertEqual(review["self_advisory"]["need"], "storage_margin")
        self.assertIsNone(review["authority"])
        self.assertTrue(review["observations"] or review["measurements"])
        profile = case.g.grant.backends["codex"]
        self.assertIsNotNone(packet.validate(profile))
        snapshot = data["h02_state"]["self_snapshot"]
        self.assertEqual(snapshot["continuity"]["membership"], "persistent_state")
        self.assertEqual(snapshot["providers"]["codex"]["membership"], "external_service")
        self.assertEqual(snapshot["providers"]["codex"]["ownership"], "unknown")
        self.assertEqual(snapshot["instruments"]["local_shell"]["membership"], "tool")
        self.assertEqual(snapshot["device"]["membership"], "device")
        self.assertIsNone(snapshot["authority"])
        from pisces_h01.continuity.dynamics_view import present
        other_role, part = present(case.g, case.tid, profile.domains)
        self.assertNotIn("self_snapshot", other_role)
        self.assertNotIn("self_snapshot", part)
        write(dict(arm="full", scenario="cwm_shared_input", trace=[
            dict(stage="real_host_threshold", free_bytes=bytes_free, ref=advisory["refs"][0],
                 advisory=review["self_advisory"], authority=review["authority"], snapshot=snapshot,
                 world_count=len(review.get("observations", ()))+len(review.get("measurements", ())))]))
