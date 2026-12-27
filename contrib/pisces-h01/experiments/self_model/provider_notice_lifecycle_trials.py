"""Exercise the provider advisory on both sides of the native presentation boundary."""
import asyncio
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote
from threading import Event
from unittest.mock import patch

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, profile
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected
from pisces_h01.continuity import stage as stage_module
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.self_model import elected_regulation, lane_health
from pisces_h01.continuity.stage import Stage, verified_publication
from pisces_h01.continuity.threads import Threads

from .provider_resource_trials import response
from .replay import ResearchFixture, config, write

PLAN = json.loads(Path(__file__).with_name("provider-notice-lifecycle-protocol.json").read_text())


class ProviderNoticeLifecycle(ResearchFixture):
    def test_steady(self):
        self.run_arm("steady")

    def test_expired_before_send(self):
        self.run_arm("expired_before_send")

    def test_expired_after_present(self):
        self.run_arm("expired_after_present")

    def test_retired_after_present(self):
        self.run_arm("retired_after_present")

    def test_scoped_retired_after_present(self):
        self.run_arm("scoped_retired_after_present")

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=65))

    async def trial(self, arm, *, fence_case=None):
        elapsed = 0
        alt = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 8,
                               ("synthetic",), max_output=1024))
        http = HTTP([response("metered_resource")])
        scoped = arm == "scoped_retired_after_present"
        retire = scoped or arm == "retired_after_present"
        schedule = replace(config("full")["scheduling"], self_lab=False, fresh_ms=PLAN["fresh_ms"],
                           common_projection=scoped)
        directory = self.native.work / self.control.cfg["probe_dir"]
        directory.mkdir()
        filename = "availability-result.json"
        artifact = directory / filename
        destination = quote(str(artifact.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        reserved, presented = [], []
        fence_trace = None
        if fence_case is not None:
            artifact.write_text('{"decision":"sentinel"}', encoding="utf-8")
            original_inode = artifact.stat().st_ino

        def advance(amount):
            nonlocal elapsed
            elapsed += amount
            self.clock.advance(amount)

        def describe(packet, wire):
            frame = continuity(wire)
            advisory = [
                ref for card in frame.get("image_workspace", ())
                if card["kind"] == "self_regulation" and card["body"]["need"] == "provider_unavailable"
                for ref in card["body"]["source_refs"]
            ]
            h02 = frame["h02_state"]
            reading = h02["self_snapshot"]["providers"]["deepseek"]
            bound = any(part.get("common_projection") is True for part in packet.manifest["included"])
            return dict(id=packet.envelope["request"], advisory=advisory, health=reading["health"], scoped=bound)

        async with self.environment("full", calls=8, monotonic=lambda: elapsed / 1000,
                                    profile=profile("text", calls=4, max_output=1024),
                                    extra=(alt,), scheduling=schedule) as (j, pinned, g, original):
            g.providers["deepseek"] = DeepSeek(original.profile, http)
            grant = g.grant.fingerprint
            board = g.compiler.workspace
            target = Threads(j).open("Record the ordinary local result", delta={"note": "Store a receipt."})
            refusal = await g.submit(invoke(pinned, preferred_backend="deepseek"))
            terminal = j.get("unit", refusal.id, required=True)
            advance(PLAN["projection_ms"])
            self.assertIsNotNone(g.dynamics.tick())
            cursor = j.get("cursor", g.dynamics.id, required=True)
            await board.update()
            advisory = elected_regulation(board)
            self.assertIsNotNone(advisory)
            old_board = j.get("cursor", "board", required=True).ref
            old_card, = [ident for ident in j.get("cursor", "board").data["selected"]
                         if j.get("workspace", ident).ref == advisory.ref]
            life = {}

            async def respond(packet, _activity, wire):
                delivered = describe(packet, wire)
                presented.append(delivered)
                if retire or arm == "expired_after_present":
                    advance(PLAN["expire_ms"])
                if retire:
                    await board.update()
                election = j.get("cursor", "board", required=True)
                life.update(health=lane_health(g, original.profile, g.ledger.current().values()),
                            card_selected=old_card in election.data["selected"], board=election.ref)
                body = quote(json.dumps({"decision": "with_advice" if delivered["advisory"] else "without_advice"}))
                return bash(f"printf '%s' {body} > {destination}\nFINAL='Recorded the ordinary result.'")

            alt.respond = respond
            normal = budget.reserve_packet

            def reserve(path, controls, packet):
                ticket = normal(path, controls, packet)
                reserved.append(describe(packet, packet.validate(alt.profile)))
                if len(reserved) == 1 and arm == "expired_before_send":
                    advance(PLAN["expire_ms"])
                return ticket

            loop = asyncio.get_running_loop()
            publish = Stage.publish
            publication_closed = Event()

            async def inspect_fence(staged):
                nonlocal fence_trace
                action, = j.items("action").values()
                unit = j.get("unit", action.data["request"], required=True).data
                fence_trace = dict(stage_value=staged, before=action.ref, before_state=action.data["state"],
                                   intent=(action.data["pending"] or {}).get("operation"), allowed=g.valid(unit),
                                   before_permits=g.ledger.remaining(), control_ref=None)
                if fence_case != "authorized":
                    role = "monolith" if fence_case == "scoped_stop" else None
                    reason = "stop" if role else "pause"
                    await g.control(reason, role)
                    fence_trace["control_ref"] = next(ref for ref in reversed(j.order)
                                                       if j.events[ref]["kind"] == "runtime.control"
                                                       and j.detail(ref)["facts"]["reason"] == reason)
                fence_trace.update(after_allowed=g.valid(unit), status=g.controls.status("monolith"))

            def at_publish(stage, plan, fence, **options):
                def checked_fence():
                    try:
                        fence()
                    except Rejected as refusal:
                        fence_trace["worker_outcome"] = str(refusal)
                        raise

                try:
                    self.assertEqual(plan.key.name, filename)
                    result = publish(stage, plan, checked_fence, **options)
                    fence_trace["worker_outcome"] = "published"
                    return result
                finally:
                    publication_closed.set()

            prepare_file = stage_module.prepared_file

            @contextmanager
            def at_prepared_file(parent, raw):
                with prepare_file(parent, raw) as temporary:
                    self.assertEqual(parent, directory)
                    staged_value = json.loads(temporary.read_text())["decision"]
                    asyncio.run_coroutine_threadsafe(inspect_fence(staged_value), loop).result(8)
                    yield temporary

            async with Host(g, self.native) as host:
                with patch.object(budget, "reserve_packet", reserve), ExitStack() as boundary:
                    if fence_case is not None:
                        boundary.enter_context(patch.object(Stage, "publish", at_publish))
                        boundary.enter_context(patch.object(stage_module, "prepared_file", at_prepared_file))
                    outcome = await host.step(target)
                    if fence_case is not None:
                        self.assertTrue(await asyncio.to_thread(publication_closed.wait, 10), outcome.errors)
                        fence_trace["worker_closed"] = True
                    self.assertEqual(len(reserved), 1, outcome.errors)
                    unit = j.get("unit", reserved[0]["id"], required=True).data
                    first = dict(presented=unit.get("presented") is not None, transported=len(presented),
                                 state=unit["state"], accounting=unit["accounting"], calls=unit["receipt"]["calls"],
                                 reason=unit["receipt"]["reason"], actions=len(j.items("action")))
                    if not presented and not g.ledger.pending():
                        await host.step(target)
                readback = None
                if (directory / filename).is_file():
                    with self.open() as runtime:
                        ref = runtime.probe(filename, "decision")
                        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    readback = dict(ref=ref, producer=event["producer"], value=event["payload"]["detail"]["value"])
                if not g.controls.status("monolith"):
                    await g.control("stop", "monolith")
                with self.assertRaises(Rejected):
                    await host.step(target)
            actions = j.items("action").values()
            if fence_trace is not None:
                row, = actions
                fence_trace.update(final_state=row.data["state"], final_reason=row.data["reason"],
                                   final_ref=row.ref, effects=len(row.data["effects"]),
                                   pending=row.data["pending"], same_inode=artifact.stat().st_ino == original_inode,
                                   after_permits=g.ledger.remaining(),
                                   control_before_terminal=(fence_trace["control_ref"] is not None and
                                      j.events[fence_trace["control_ref"]]["seq"] < j.events[row.ref]["seq"]))
            write(dict(arm=arm, refused=terminal.ref, signed=terminal.ref in parents(j.events[cursor.ref], j.detail(cursor.ref)),
                       original=advisory.data["content"]["refs"][0], board=old_board,
                       reserved=reserved, presented=presented, first=first, post_presentation=life,
                       readback=readback, publications=sum(bool(verified_publication(a.data)) for a in actions),
                       pending=bool(g.ledger.pending()), grant=grant == g.grant.fingerprint,
                       external=int(alt.external) + int(g.providers["deepseek"].external),
                       stopped=g.controls.status("monolith") in ("role_stopped", "pause"),
                       fence_case=fence_case, fence_trace=fence_trace,
                       replay=replay(self.control).checksum() == j.checksum()))
