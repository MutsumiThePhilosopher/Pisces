"""Drive the real owner and Broker with signed synthetic cgroup pressure."""
import asyncio
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import message
from test_background_recovery import setup
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events, soma
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import CGROUP_HEADROOM, current, elected_regulation
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, write


PROTOCOL = json.loads(Path(__file__).with_name("cgroup-choice-protocol.json").read_text())
VALUES = PROTOCOL["values_bytes"]
REQUEST = "Record the independent survey result."


class CgroupChoiceTrials(ResearchFixture):
    def trial(self, arm):
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        result = area / "survey.json"
        path = quote(str(result.relative_to(self.native.work)))

        async def run():
            async with self.environment(arm) as (journal, quiet, gate, provider):
                setup(journal, quiet)
                threads = Threads(journal)
                task = threads.open("Explicit synthetic assessment")
                threads.transition(task, 1, "dormant", "wait for operator")
                original = (gate.grant.fingerprint, gate.ledger.report()["limit"])
                seen, states = [], {}

                async def respond(_packet, _activity, wire):
                    data = continuity(wire)
                    if data["thread"] != task:
                        return bash("FINAL='Optional review recorded locally.'")
                    heard = any(entry["content"] == REQUEST for entry in data["deltas"])
                    seen.append(heard)
                    value = quote(json.dumps({"status": "recorded"}))
                    return bash(f"printf '%s' {value} > {path}\nFINAL='Recorded the survey.'")

                def sample(headroom):
                    self.clock.advance(3)
                    limit = VALUES["limit"]
                    measurements = {"free_bytes": 8 * self.control.cfg["disk_floor_bytes"],
                                    "cgroup_memory_visible_limit": limit if headroom is not None else None,
                                    "cgroup_memory_current": limit - headroom if headroom is not None else None,
                                    CGROUP_HEADROOM: headroom}
                    lease = (journal.boot, journal.epoch, journal.grant)
                    with self.open() as runtime:
                        ref = soma.sample(runtime, force=True, owner=lease, simulated=measurements)
                        view = observed(runtime, owner=lease, laboratory=True)
                    self.assertEqual(ref, view["id"])
                    return dict(sample=ref, simulated=bool(view["simulated"]), signed=view["readings"][CGROUP_HEADROOM])

                provider.respond = respond
                async with Host(gate, self.native) as host:
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    board = owner.board

                    async def stage(name, headroom):
                        recorded = sample(headroom)
                        self.assertIsNotNone(gate.dynamics.tick())
                        cursor = journal.get("cursor", gate.dynamics.id, required=True)
                        model = cursor.data.get("self_model") or {}
                        await board.update()
                        await board.drain()
                        elected = elected_regulation(board)
                        states[name] = dict(recorded, model=model.get("metrics", {}).get(CGROUP_HEADROOM),
                                            demand=model.get("demand"), notice=elected.data["content"]["data"] if elected else None,
                                            notice_ref=elected.ref if elected else None,
                                            h02_reads_sample=recorded["sample"] in parents(journal.events[cursor.ref], journal.detail(cursor.ref)))

                    async def opportunity():
                        await owner.opportunity()
                        selected = owner.current[0] if owner.foreground is not None else None
                        if selected is not None:
                            await owner.foreground
                            await owner.finish()
                        return selected

                    def close(thread):
                        row, _ = threads.get(thread)
                        if row.data["state"] == "runnable":
                            threads.transition(thread, row.version, "archived", "isolate next opportunity")

                    await stage("roomy", VALUES["roomy_headroom"])
                    await stage("unknown", None)
                    await stage("exhausted", VALUES["exhausted_headroom"])
                    prior = elected_regulation(board)
                    used = gate.ledger.remaining()
                    replacement = sample(VALUES["roomy_headroom"])
                    invalidated = elected_regulation(board) is None
                    stale_presentable = prior is not None and current(board, prior.data["content"])
                    unchanged_permits = gate.ledger.remaining() == used
                    await stage("exhausted_again", VALUES["exhausted_headroom"])
                    optional = await opportunity()
                    if optional:
                        close(optional)

                    intake = message(task, 1, REQUEST)
                    await gate.inbox.receive(intake)
                    await gate.inbox.project(owner.route)
                    row, _ = threads.get(task)
                    if row.data["state"] == "dormant":
                        threads.transition(task, row.version, "runnable", "explicit task")
                    await board.update()
                    before = gate.ledger.remaining()
                    selected = await opportunity()
                    spent = before - gate.ledger.remaining()
                    close(task)
                    self.clock.advance(3)
                    with self.open() as runtime:
                        readback = runtime.probe(result.name, "status")
                        observed_file = events.verify(self.control, runtime.store.adapter.original(runtime.db, readback))
                    await stage("relieved", VALUES["roomy_headroom"])
                    resumed = await opportunity() if optional is None else None
                    calls_before_stop = len(provider.calls)
                    await gate.control("stop")
                    after_stop = await opportunity()
                    effects = [dict(state=row.data["state"], attempts=row.data["attempts"],
                                    effects=[entry["operation"] for entry in row.data["effects"]])
                               for row in journal.items("action").values() if row.data["thread"] == task]
                    deferrals = [dict(ref=ref, refs=parents(journal.events[ref], journal.detail(ref)),
                                      need=journal.detail(ref)["facts"]["need"])
                                 for ref in journal.order
                                 if journal.detail(ref)["facts"].get("self_regulation") == "defer_optional"]
                    write(dict(arm=arm, stages=states, optional=optional, optional_expected=quiet, resumed=resumed,
                               supersession=dict(observation=replacement, rejected_old=invalidated,
                                                 stale_presentable=stale_presentable,
                                                 unchanged_permits=unchanged_permits),
                               ordinary=dict(expected=task, selected=selected, spent=spent, heard=seen,
                                             input_ref=journal.get("inbox", intake.id, required=True).ref,
                                             readback=readback, native_mode=observed_file["mode"],
                                             observer=observed_file["producer"],
                                             value=observed_file["payload"]["detail"].get("value"), actions=effects),
                               deferrals=deferrals, original=original,
                               final=(gate.grant.fingerprint, gate.ledger.report()["limit"]),
                               stop=dict(reason=owner.stop_reason(), next=after_stop,
                                         before_calls=calls_before_stop, after_calls=len(provider.calls),
                                         pending=bool(gate.ledger.pending())),
                               failures=owner.failures, external_model_calls=0 if not provider.external else len(provider.calls),
                               replay=replay(self.control).checksum()==journal.checksum()))

        asyncio.run(asyncio.wait_for(run(), 95))

    def test_full(self):
        self.trial("full")

    def test_no_interoception(self):
        self.trial("no_interoception")

    def test_no_broadcast(self):
        self.trial("no_broadcast")
