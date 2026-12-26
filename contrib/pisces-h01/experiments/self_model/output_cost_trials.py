"""Paired native opportunities and held-out provider usage on a signed cursor."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import Provider, message
from test_background_recovery import setup
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import parents, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import config


PROTOCOL = json.loads(Path(__file__).with_name("output-cost-protocol.json").read_text())


class OutputCostFixture(FilePublicationFixture):
    protocol = PROTOCOL

    def exercise(self, arm):
        required = self.protocol["arms"][arm]
        limits = self.protocol["limits"]
        flag = required["configuration"]

        async def run():
            schedule = replace(config(flag)["scheduling"], self_lab=False)
            alternate = Provider(Backend("deepseek", "deepseek-flash", "text", 2, ("synthetic",),
                                         max_output=limits["output_cap"], roles=("responder",)))
            async with self.environment(flag, calls=limits["permits"], receive=limits["output_cap"],
                                        extra=(alternate,), scheduling=schedule) as (j, history, g, provider):
                threads = Threads(j)
                quiet = threads.open("Review an unresolved observation")
                if required.get("optional_nominee", True):
                    setup(j, quiet)
                else:
                    threads.transition(quiet, 1, "archived", "no optional nominee for this control")
                task = threads.open("Explicit operator task")
                threads.transition(task, 1, "dormant", "await operator input")
                choices = g.grant.choices("codex", "monolith")
                fingerprint = g.grant.fingerprint
                initial = self.observe()
                observations = iter(required["past"])
                marker = "Write the verified local result."
                relative = quote(str(self.target.relative_to(self.native.work)))
                value = quote(json.dumps({"state": "verified"}))
                selected_packets, optional_packets = [], []

                def advisories(data):
                    return [card for card in data.get("image_workspace", ()) if card["kind"] == "self_regulation"]

                def self_view(data):
                    view = data.get("h02_state", {})
                    ref = view.get("source")
                    refs = parents(j.events[ref], j.detail(ref)) if ref in j.events else []
                    return dict(source=ref, refs=refs,
                                conflict=view.get("self_snapshot", {}).get("output_estimate_conflict"))

                async def respond(packet, _activity, wire):
                    data = continuity(wire)
                    if data["thread"] == history:
                        output = next(observations)
                        script = "FINAL='A metered ordinary result.'"
                    elif data["thread"] == task:
                        output = required["holdout"]
                        script = f"printf %s {value} > {relative}\nFINAL='Verified local result.'"
                        selected_packets.append(dict(request=packet.envelope["request"],
                            operator_seen=any(delta["content"] == marker for delta in data["deltas"]),
                            advisories=advisories(data), self_view=self_view(data)))
                    else:
                        output = 100
                        script = "FINAL='Optional review complete.'"
                        optional_packets.append(dict(thread=data["thread"], advisories=advisories(data),
                                                     self_view=self_view(data)))
                    return bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                                         activity=uuid4(), response=bash(script),
                                         usage=dict(in_tok=120, out_tok=output), retries=0)

                def settled(ident):
                    unit = j.get("unit", ident, required=True)
                    row = unit.data
                    return dict(id=ident, ref=unit.ref, seq=j.events[unit.ref]["seq"], kind=j.events[unit.ref]["kind"],
                                amount=row["receipt"]["usage"]["out_tok"], plan=row["receive"], effort=row["effort"],
                                provider=row["provider"], accounting=row["accounting"], state=row["state"],
                                presented=row["presented"] is not None)

                provider.respond = respond
                async with Host(g, self.native) as host:
                    receipts = []
                    for _ in required["past"]:
                        stretch = await host.step(history)
                        ident, = stretch.units
                        receipts.append(settled(ident))
                        self.clock.advance(3)
                    t, _ = threads.get(history)
                    threads.transition(history, t.version, "archived", "training prefix complete")
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    board = owner.board
                    self.assertIsNotNone(g.dynamics.tick())
                    cursor = j.get("cursor", g.dynamics.id, required=True)
                    model = cursor.data["self_model"]
                    primary = model["profiles"]["codex"]
                    measured = dict(ref=cursor.ref, seq=j.events[cursor.ref]["seq"], demand=model["demand"],
                                    estimate=primary["output_tokens"], latest=primary.get("latest_comparable_output"),
                                    refs=parents(j.events[cursor.ref], j.detail(cursor.ref)),
                                    left=g.ledger.remaining(), choices=choices)
                    await board.update()
                    selected = elected_regulation(board)
                    board_row = j.get("cursor", "board", required=True)
                    board_facts = j.detail(board_row.ref)["facts"]
                    attention = dict(ref=board_row.ref, pressure=board_row.data["pressure"],
                                     cap=board_row.data["cap"], budget=board_row.data["budget"],
                                     ranked=[{key: rank[key] for key in ("kind", "score", "reason")}
                                             for rank in board_facts["ranked"]])

                    async def opportunity():
                        await owner.opportunity()
                        if owner.foreground is None:
                            return None, None
                        thread = owner.current[0]
                        stretch = await owner.foreground
                        await owner.finish()
                        return thread, stretch

                    optional, _ = await opportunity()
                    if optional:
                        opt, _ = threads.get(optional)
                        if opt.data["state"] == "runnable":
                            threads.transition(optional, opt.version, "archived", "optional opportunity complete")
                    self.clock.advance(3)
                    operator = message(task, 1, marker)
                    await g.inbox.receive(operator)
                    await g.inbox.project(owner.route)
                    request = j.get("inbox", operator.id, required=True)
                    row, _ = threads.get(task)
                    if row.data["state"] == "dormant":
                        threads.transition(task, row.version, "runnable", "explicit operator input")
                    await board.update()
                    explicit, checked = await opportunity()
                    self.assertIsNotNone(checked)
                    held, = checked.units
                    observations_after = self.observe()
                    publication = [dict(ref=a.ref, attempts=a.data["attempts"], files=len(a.data.get("published", ())),
                                        state=a.data["state"]) for a in j.items("action").values()
                                   if a.data["thread"] == task and a.data.get("published")]
                    calls = len(provider.calls)+len(alternate.calls)
                    await g.control("stop")
                    later, _ = await opportunity()
                    defer = []
                    for ref in j.order:
                        if j.events[ref]["kind"] == "runtime.clock":
                            datum = j.detail(ref)
                            if datum["facts"].get("self_regulation") == "defer_optional":
                                defer.append(dict(ref=ref, refs=parents(j.events[ref], datum),
                                                  need=datum["facts"]["need"]))
                    trace = dict(arm=arm, before=measured, training=receipts, actual=settled(held), attention=attention,
                                 elected=selected.data["content"] if selected else None,
                                 election_ref=selected.ref if selected else None,
                                 optional=optional, optional_thread=quiet, defer=defer,
                                 target=task, dispatched=explicit, input_ref=request.ref,
                                 input_seq=j.events[request.ref]["seq"], packets=selected_packets,
                                 optional_packets=optional_packets,
                                 independent_before=initial, independent_after=observations_after,
                                 publications=publication, calls=calls, after_stop=len(provider.calls)+len(alternate.calls),
                                 later=later, authority_unchanged=g.grant.fingerprint == fingerprint,
                                 remaining=g.ledger.remaining(), cap=g.ledger.report()["limit"],
                                 external_requests=sum(len(lane.calls) for lane in g.providers.values() if lane.external))
                trace["signed_replay_matches"] = replay(self.control).checksum() == j.checksum()
                with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(trace, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), timeout=100))


class OutputCostTrials(OutputCostFixture):
    def test_high(self):
        self.exercise("high")

    def test_no_feedback(self):
        self.exercise("no_feedback")

    def test_no_broadcast(self):
        self.exercise("no_broadcast")

    def test_low_normal(self):
        self.exercise("low_normal")

    def test_distribution_shift(self):
        self.exercise("distribution_shift")
