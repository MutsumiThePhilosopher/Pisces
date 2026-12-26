"""Measure native scheduling immediately after a comparable provider settlement."""
import asyncio
from dataclasses import replace
import json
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
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import config, write


PLAN = json.loads(Path(__file__).with_name("output-settlement-advice-protocol.json").read_text())


class OutputSettlementAdvice(FilePublicationFixture):
    def exercise(self, arm):
        spec = PLAN["arms"][arm]
        limits = PLAN["limits"]

        async def run():
            schedule = replace(config("full")["scheduling"], self_lab=False)
            alternate = Provider(Backend("deepseek", "deepseek-flash", "text", 2, ("synthetic",),
                                         max_output=limits["output_cap"], roles=("responder",)))
            async with self.environment("full", calls=limits["permits"], receive=limits["output_cap"],
                                        extra=(alternate,), scheduling=schedule) as (j, history, g, provider):
                threads = Threads(j)
                optional = threads.open("Review an unresolved observation")
                setup(j, optional)
                explicit = threads.open("Explicit operator task")
                threads.transition(explicit, 1, "dormant", "await operator input")
                board = g.compiler.workspace
                grant = g.grant.fingerprint
                initial = self.observe()
                warm = iter(PLAN["history"])
                fourth = False
                inflight = {}
                explicit_seen = False
                marker = "Write the verified settlement fixture result."
                target = quote(str(self.target.relative_to(self.native.work)))
                verified = quote(json.dumps({"state": "verified"}))

                async def respond(packet, _activity, wire):
                    nonlocal explicit_seen
                    data = continuity(wire)
                    ident = packet.envelope["request"]
                    if data["thread"] == history:
                        script = "FINAL='A metered ordinary result.'"
                        if fourth:
                            self.assertIsNotNone(await asyncio.to_thread(g.dynamics.tick))
                            await board.update()
                            cursor = j.get("cursor", g.dynamics.id, required=True)
                            advisory = elected_regulation(board)
                            self.assertIsNotNone(advisory)
                            model = cursor.data["self_model"]
                            snapshot = model["profiles"][g.grant.primary]["output_tokens"]
                            inflight.update(ref=cursor.ref, seq=j.events[cursor.ref]["seq"], advice=advisory.ref,
                                            need=model["demand"], estimate=snapshot["point"],
                                            source=snapshot["refs"][0], left=g.ledger.remaining(), request=ident,
                                            request_presented=bool(j.get("unit", ident, required=True).data["presented"]))
                            output = spec["new_output"]
                        else:
                            output = next(warm)
                    elif data["thread"] == explicit:
                        explicit_seen = any(delta["content"] == marker for delta in data["deltas"])
                        output = 512
                        script = f"printf %s {verified} > {target}\nFINAL='Verified local result.'"
                    else:
                        output = 128
                        script = "FINAL='Optional review complete.'"
                    return bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                                         activity=uuid4(), response=bash(script),
                                         usage=dict(in_tok=120, out_tok=output), retries=0)

                provider.respond = respond
                async with Host(g, self.native) as host:
                    self.assertIsNotNone(await asyncio.to_thread(g.dynamics.tick, "idle"))
                    for _ in PLAN["history"]:
                        await host.step(history)
                        self.clock.advance(3)
                    fourth = True
                    stretch = await host.step(history)
                    ident, = stretch.units
                    terminal = j.get("unit", ident, required=True)
                    result = dict(request=ident, seq=j.events[terminal.ref]["seq"], ref=terminal.ref,
                                  left=g.ledger.remaining(), cap=terminal.data["receive"],
                                  accounting=terminal.data["accounting"],
                                  output=terminal.data["receipt"]["usage"]["out_tok"])
                    row, _ = threads.get(history)
                    threads.transition(history, row.version, "archived", "metered prefix complete")
                    if spec["project_after_settlement"]:
                        self.assertIsNotNone(await asyncio.to_thread(g.dynamics.tick))
                        await board.update()
                    actual = j.get("cursor", g.dynamics.id, required=True)
                    pre_opportunity = dict(ref=actual.ref, changed_cursor=actual.ref != inflight["ref"],
                                           need=actual.data["self_model"]["demand"])
                    owner = Cognition(host)
                    host.authorize = owner.authorize

                    async def opportunity():
                        await owner.opportunity()
                        if owner.foreground is not None:
                            tid = owner.current[0]
                            await owner.foreground
                            await owner.finish()
                            return tid
                        return None

                    calls_before = len(provider.calls)
                    optional_tid = await opportunity()
                    optional_calls = len(provider.calls) - calls_before
                    if optional_tid:
                        row, _ = threads.get(optional_tid)
                        if row.data["state"] == "runnable":
                            threads.transition(optional_tid, row.version, "archived", "optional opportunity complete")
                    deferrals = []
                    for ref in j.order:
                        if j.events[ref]["kind"] == "runtime.clock":
                            detail = j.detail(ref)
                            if detail["facts"].get("self_regulation") == "defer_optional":
                                aware, = parents(j.events[ref], detail)
                                deferrals.append(aware)

                    await g.inbox.receive(message(explicit, 1, marker))
                    await g.inbox.project(owner.route)
                    row, _ = threads.get(explicit)
                    if row.data["state"] == "dormant":
                        threads.transition(explicit, row.version, "runnable", "explicit operator input")
                    self.assertEqual(await opportunity(), explicit)
                    readback = self.observe()
                    actions = [dict(ref=a.ref, state=a.data["state"], attempts=a.data["attempts"],
                                    readback_link=verified_publication(a.data))
                               for a in j.items("action").values() if a.data["thread"] == explicit]
                    count = len(provider.calls)
                    await g.control("stop")
                    self.assertIsNone(await opportunity())
                    write(dict(arm=arm, inflight=inflight, terminal=result, pre_opportunity=pre_opportunity,
                               initial=initial, deferrals=deferrals, optional_calls=optional_calls,
                               explicit_seen=explicit_seen, explicit_actions=actions, readback=readback,
                               grant_unchanged=g.grant.fingerprint == grant, replay=replay(self.control).checksum() == j.checksum(),
                               pending=bool(g.ledger.pending()), calls_after_stop=len(provider.calls)-count,
                               external_calls=sum(len(p.calls) for p in g.providers.values() if p.external)))

        asyncio.run(asyncio.wait_for(run(), 100))

    def test_low_unprojected(self):
        self.exercise("low_unprojected")

    def test_low_projected(self):
        self.exercise("low_projected")

    def test_high_unprojected(self):
        self.exercise("high_unprojected")
