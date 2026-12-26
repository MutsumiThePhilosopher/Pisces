"""Native capability choice under a frozen amount margin and identical permits."""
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
from pisces_h01.continuity.providers.tariff import quoted
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import config, timeline


PROTOCOL = json.loads(Path(__file__).with_name("money-view-protocol.json").read_text())


class MoneyViewTrials(FilePublicationFixture):
    def exercise(self, arm):
        rule = PROTOCOL["arms"][arm]
        flags = rule["configuration"]
        calls = PROTOCOL["calls"]
        usage = PROTOCOL["tokens"]
        primary = quoted("deepseek-flash", "tools", calls, cap=1_000_000, max_output=1024)
        peak = primary.price(primary.max_input, primary.max_output)
        amount = primary.price(usage["in_tok"], usage["out_tok"], usage["cached"])
        room = 3 * amount if rule["room"] == "normal" else amount // 2
        primary = replace(primary, cost_cap=peak + amount + room)
        alternate = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 1, ("synthetic",),
                                     max_output=1024, roles=("responder",)))

        async def run():
            options = dict(calls=calls, receive=primary.max_output, profile=primary, extra=(alternate,),
                           scheduling=replace(config(flags)["scheduling"], self_lab=False))
            async with self.environment(flags, **options) as (j, history, g, provider):
                threads = Threads(j)
                optional = threads.open("Optional sourced interpretation")
                setup(j, optional)
                task = threads.open("Later independently observed operator task")
                threads.transition(task, 1, "dormant", "await independent input")
                before = self.observe()
                visible, workings = [], []
                relative = quote(str(self.target.relative_to(self.native.work)))

                async def respond(packet, _activity, wire):
                    data = continuity(wire)
                    thread = data["thread"]
                    workings.append(thread)
                    script = "FINAL='Local fixed response'"
                    if thread == task:
                        visible.extend(card["body"].get("need") for card in data.get("image_workspace", ())
                                       if card["kind"] == "self_regulation")
                        script = f"printf '%s' '{{\"state\":\"validated\"}}' > {relative}\nFINAL='Local task done'"
                    return bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                                         activity=uuid4(), response=bash(script), usage=usage, retries=0)

                def health():
                    cursor = j.get("cursor", g.dynamics.id) if g.dynamics else None
                    state = cursor.data.get("self_model") if cursor else None
                    return (state or {}).get("profiles", {}).get("deepseek", {}), state, cursor

                provider.respond = respond
                async with Host(g, self.native) as host:
                    first = await host.step(history)
                    receipt, = first.units
                    row = j.get("unit", receipt, required=True)
                    t, _ = threads.get(history)
                    threads.transition(history, t.version, "archived", "one metered observation")
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    if g.dynamics:
                        g.dynamics.tick()
                    await owner.board.update()
                    lane, view, cursor = health()
                    selected = elected_regulation(owner.board)
                    observed = dict(permit_available=lane.get("permit_available"), money=lane.get("money"),
                                    demand=view["demand"] if view else None,
                                    refs=parents(j.events[cursor.ref], j.detail(cursor.ref)) if view else [],
                                    elected=selected.data["content"]["data"] if selected else None,
                                    permits=g.ledger.remaining())

                    async def opportunity():
                        await owner.opportunity()
                        if owner.foreground:
                            await owner.foreground
                            await owner.finish()

                    await opportunity()
                    optionalran = optional in workings
                    t, _ = threads.get(optional)
                    if t.data["state"] == "runnable":
                        threads.transition(optional, t.version, "archived", "end optional comparison")
                    self.clock.advance(3)
                    incoming = message(task, 1, "Publish the validated local result")
                    await g.inbox.receive(incoming)
                    await g.inbox.project(owner.route)
                    nt, _ = threads.get(task)
                    if nt.data["state"] == "dormant":
                        threads.transition(task, nt.version, "runnable", "explicit operator task")
                    await owner.board.update()
                    await opportunity()
                    after = self.observe()
                    if g.dynamics:
                        g.dynamics.tick()
                    post, _, _ = health()
                    task_rows = [r.data for r in g.ledger.current().values() if r.data["thread"] == task]
                    reserved_calls = len(provider.calls)
                    await g.control("stop")
                    await opportunity()
                    await owner.board.drain()
                    actions = [r.ref for r in j.items("action").values()
                               if r.data["thread"] == task and r.data.get("published")]
                    outcome = dict(arm=arm, observed=observed, source=row.ref, amount=row.data["amount"],
                                   peak=peak, cap=primary.cost_cap, room=room, heldout=task_rows[0]["amount"] if task_rows else None,
                                   optional=optionalran, performed=task in workings, visible=visible,
                                   initial=before, last=after, publication=actions, post_available=post.get("permit_available"),
                                   post_money=post.get("money"), permits_after=g.ledger.remaining(),
                                   reservations=g.ledger.report()["used"], after_stop=len(provider.calls)-reserved_calls,
                                   pending=len(g.ledger.pending()), authority_unchanged=g.grant.backends["deepseek"] == primary,
                                   replay=replay(self.control).checksum()==j.checksum(), external=provider.external)
                    with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
                    with Path(os.environ["PISCES_SELF_TRACE"]).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"arm":arm, "timeline":timeline(j)}, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), timeout=80))

    def test_full(self):
        self.exercise("full")

    def test_no_broadcast(self):
        self.exercise("no_broadcast")

    def test_no_feedback(self):
        self.exercise("no_feedback")

    def test_fixed_monitor(self):
        self.exercise("fixed_monitor")

    def test_normal(self):
        self.exercise("normal")
