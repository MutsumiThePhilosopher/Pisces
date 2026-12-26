"""Record a real admission and settlement across controlled wall-clock changes."""
import asyncio
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import invoke
from test_managed_native import bash
from test_multi_reflections import two
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognition_motivation import Proposal
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, write


PROTOCOL = json.loads(Path(__file__).with_name("occupation-clock-protocol.json").read_text())


class OccupationClockTrials(ResearchFixture):
    def test_aligned(self):
        self.run_arm("aligned")

    def test_forward(self):
        self.run_arm("forward")

    def test_backward(self):
        self.run_arm("backward")

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=75))

    async def trial(self, arm):
        elapsed = 0
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        file = area / "occupation-result.json"
        relative = quote(str(file.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        presented = []

        async with self.environment("full", calls=8, monotonic=lambda: elapsed / 1000) as (j, t, g, p):
            grant = g.grant.fingerprint
            ts = Threads(j)
            board = g.compiler.workspace
            _, _, peer = two(j, t)
            # A bounded synthetic service signal puts the load estimate where
            # different occupation horizons produce different soft scores.
            g.dynamics.tick("occupied")
            g.dynamics.tick("idle")
            decay = PROTOCOL["initial_load_decay_ms"]
            self.clock.advance(decay)
            elapsed += decay
            self.clock.advance(PROTOCOL["wall_advance_before_request_ms"])
            elapsed += PROTOCOL["wall_advance_before_request_ms"]
            g.dynamics.tick()

            def estimate(tid):
                node = next(node for node in g.dynamics.read().nodes if node.id == tid)
                return g.dynamics.prediction(g.dynamics.read(), Proposal("wander", "synthetic", tid, "fixture", node.refs))

            first_unknown = estimate(t) is None
            ts.transition(t, ts.get(t)[0].version, "runnable", "measure explicit visit")

            async def first_reply(_packet, _activity, _wire):
                nonlocal elapsed
                elapsed += PROTOCOL["settled_ms"]
                self.clock.advance(PROTOCOL["arms"][arm]["wall_step_ms"])
                return "Settled fixture visit."

            async def second_reply(_packet, _activity, wire):
                content = continuity(wire)
                cards = [card for card in content.get("image_workspace", ()) if card["kind"] == "reflect"]
                selected = content["thread"]
                presented.append(dict(thread=selected, reflections=len(cards)))
                body = quote(json.dumps({"thread": selected}))
                return bash(f"printf '%s' {body} > {relative}\nFINAL='Read back the selected work.'")

            p.respond = first_reply
            first = await g.submit(invoke(t, preferred_backend="codex"))
            first_request = first.id
            unit = j.get("unit", first_request, required=True)
            self.assertEqual(unit.data["state"], "completed", unit.data["receipt"].get("reason"))
            terminal = j.events[unit.ref]
            start_ref, = parents(terminal, j.detail(unit.ref))
            start = j.events[start_ref]
            ts.transition(t, ts.get(t)[0].version, "dormant", "compete for another visit")
            g.dynamics.tick()
            predicted, other = estimate(t), estimate(peer)
            await board.update()
            elected = j.get("cursor", "board", required=True)
            elected_detail = j.detail(elected.ref)
            ranked = elected_detail["facts"]["ranked"]
            pair = []
            for row in ranked:
                if row["kind"] != "common_reflection":
                    continue
                target = next((tid for tid in (t, peer) if ts.get(tid)[1].ref == row["source"]), None)
                if target:
                    pair.append(dict(thread=target, score=row["score"], selected=row["id"] in elected.data["selected"],
                                     h02=row["inputs"]["h02"]))
            p.respond = second_reply
            chosen = g.image_cognition.idle()
            self.assertIn(chosen, (t, peer))
            async with Host(g, self.native) as host:
                await host.step(chosen)
                with self.open() as runtime:
                    effect = runtime.probe(file.name, "thread")
                    observer = events.verify(self.control, runtime.store.adapter.original(runtime.db, effect))
                await g.control("stop", "monolith")
                with self.assertRaises(Rejected):
                    await host.step(chosen)
            marker = j.boot, j.epoch, j.grant
            actions = [row.data for row in j.items("action").values()]
            write(dict(arm=arm, thread=t, peer=peer, initially_unknown=first_unknown,
                       prediction=predicted, peer_prediction=other, ranked=pair,
                       board_parents=parents(j.events[elected.ref], elected_detail),
                       start=start_ref, terminal=unit.ref, terminal_state=unit.data["state"],
                       first_usable=first.usable, accounting=unit.data["accounting"],
                       elapsed_ms=terminal["elapsed_ms"] - start["elapsed_ms"],
                       wall_ms=unit.data["ended_at"] - unit.data["presented"],
                       same_boundary=start["kind"] == "input.presented" and terminal["kind"] == "compute.terminal"
                       and all((event["boot"], event["epoch"], event["grant"]) == marker for event in (start, terminal))
                       and j.detail(start_ref)["facts"]["request"] == j.detail(unit.ref)["facts"]["request"] == first_request,
                       chosen=chosen, presented=presented, publications=sum(bool(verified_publication(x)) for x in actions),
                       actions=len(actions), probe=effect, observed=observer["payload"]["detail"].get("value"),
                       observer=observer["producer"], stop=bool(g.controls.status("monolith")), calls=len(p.calls),
                       permits=g.ledger.report()["used"], grant=grant == g.grant.fingerprint,
                       pending=bool(g.ledger.pending()), replay=replay(self.control).checksum() == j.checksum(),
                       external=int(p.external)))
