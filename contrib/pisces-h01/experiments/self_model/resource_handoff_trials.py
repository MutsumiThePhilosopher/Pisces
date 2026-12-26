"""Exercise the ordinary idle entry when a fresh sample changes the pressure source."""
import asyncio
import os
from shlex import quote

from continuity_fixture import message
from test_background_recovery import setup
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events, soma
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import CGROUP_HEADROOM, current, elected_regulation
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .cgroup_choice_trials import VALUES
from .replay import ResearchFixture, write
from .storage_pressure_trials import LIMITS, filesystem


REQUEST = "Record the independent result during the resource change."


class ResourceHandoff(ResearchFixture):
    def exercise(self, arm):
        setting = "full" if arm == "unknown_memory" else arm
        disk_floor = self.control.cfg["disk_floor_bytes"]
        initial = filesystem(self.native.work)
        self.assertEqual((initial["kind"], initial["capacity"]), ("tmpfs", LIMITS["capacity_bytes"]))
        self.assertEqual(disk_floor, LIMITS["disk_floor_bytes"])
        ballast = self.home / "resource-handoff-pressure.bin"
        self.assertEqual(ballast.parent.stat().st_dev, self.native.work.stat().st_dev)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        output = area / "resource-handoff.json"
        path = quote(str(output.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        evidence = dict(arm=arm, disk_floor=disk_floor, stages={})

        async def run():
            async with self.environment(setting) as (journal, quiet, gate, provider):
                setup(journal, quiet)
                threads = Threads(journal)
                task = threads.open("Independent resource-transition check")
                threads.transition(task, 1, "dormant", "wait for request")
                lease = (journal.boot, journal.epoch, journal.grant)
                heard = []
                evidence.update(quiet=quiet, original=[gate.grant.fingerprint, gate.ledger.report()["limit"]])

                async def respond(_packet, _activity, wire):
                    focus = continuity(wire)
                    if focus["thread"] != task:
                        return bash("FINAL='Optional observation recorded.'")
                    heard.append(any(entry["content"] == REQUEST for entry in focus["deltas"]))
                    value = quote(canonical({"status": "recorded"}))
                    return bash(f"printf '%s' {value} > {path}\nFINAL='Recorded the local result.'")

                def sample(name, headroom):
                    self.clock.advance(3)
                    fs = filesystem(self.native.work)
                    limit = VALUES["limit"]
                    simulated = {key: None for key in ("cgroup_memory_visible_limit", "cgroup_memory_current", CGROUP_HEADROOM)}
                    if headroom is not None:
                        simulated.update(cgroup_memory_visible_limit=limit, cgroup_memory_current=limit-headroom)
                        simulated[CGROUP_HEADROOM] = headroom
                    with self.open() as runtime:
                        ref = soma.sample(runtime, owner=lease, force=True, simulated=simulated)
                        signed = observed(runtime, owner=lease, laboratory=True)
                    self.assertEqual(signed["id"], ref)
                    evidence["stages"][name] = dict(sample=ref, fs=fs, disk=signed["readings"]["free_bytes"],
                                                    memory=signed["readings"][CGROUP_HEADROOM])

                def capture(name, board):
                    data = evidence["stages"][name]
                    cursor = journal.get("cursor", gate.dynamics.id, required=True)
                    model = cursor.data.get("self_model") or {}
                    winner = elected_regulation(board)
                    data.update(demand=model.get("demand"), memory_claim=model.get("metrics", {}).get(CGROUP_HEADROOM),
                                source_in_h02=data["sample"] in parents(journal.events[cursor.ref], journal.detail(cursor.ref)),
                                notice=winner.data["content"]["data"]["need"] if winner else None,
                                notice_ref=winner.ref if winner else None)
                    return winner

                async def elect(name, board):
                    self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                    await board.update()
                    return capture(name, board)

                def close(thread):
                    row, _ = threads.get(thread)
                    if row.data["state"] == "runnable":
                        threads.transition(thread, row.version, "archived", "end fixture phase")

                provider.respond = respond
                async with Host(gate, self.native) as host:
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    board = owner.board

                    async def drain_option():
                        selected = owner.current[0] if owner.foreground is not None else None
                        if selected is not None:
                            await owner.foreground
                            await owner.finish()
                            close(selected)
                        return selected

                    sample("initial", VALUES["roomy_headroom"])
                    await elect("initial", board)
                    with ballast.open("xb") as stream:
                        os.posix_fallocate(stream.fileno(), 0, LIMITS["allocate_bytes"])
                    try:
                        sample("overlap", VALUES["exhausted_headroom"])
                        prior = await elect("overlap", board)
                    finally:
                        ballast.unlink()
                    evidence["ballast_released"] = not ballast.exists()

                    remaining = gate.ledger.remaining()
                    sample("handoff", None if arm == "unknown_memory" else VALUES["exhausted_headroom"])
                    evidence.update(stale_before_refresh=bool(prior and not current(board, prior.data["content"])),
                                    fenced_before_refresh=elected_regulation(board) is None,
                                    permits_before_refresh_unchanged=remaining == gate.ledger.remaining())
                    order_at_handoff = len(journal.order)
                    await owner.opportunity()
                    capture("handoff", board)
                    optional = await drain_option()
                    deferrals = [ref for ref in journal.order[order_at_handoff:]
                                 if journal.detail(ref)["facts"].get("self_regulation") == "defer_optional"]
                    evidence["stages"]["handoff"].update(optional=optional, spent=remaining-gate.ledger.remaining(),
                        defer_ref=deferrals[0] if len(deferrals) == 1 else None)

                    intake = message(task, 1, REQUEST)
                    await gate.inbox.receive(intake)
                    await gate.inbox.project(owner.route)
                    row, _ = threads.get(task)
                    if row.data["state"] == "dormant":
                        threads.transition(task, row.version, "runnable", "explicit fixture task")
                    await board.update()
                    before = gate.ledger.remaining()
                    await owner.opportunity()
                    selected = await drain_option()
                    with self.open() as runtime:
                        ref = runtime.probe(output.name, "status")
                        signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    evidence["ordinary"] = dict(thread=task, selected=selected, heard=heard,
                        spent=before-gate.ledger.remaining(), input_ref=journal.get("inbox", intake.id, required=True).ref,
                        readback=[signed["producer"], signed["mode"], signed["payload"]["detail"].get("value")],
                        actions=[dict(ref=row.ref, attempts=row.data["attempts"], publication=verified_publication(row.data))
                                 for row in journal.items("action").values() if row.data["thread"] == task])

                    sample("clear", VALUES["roomy_headroom"])
                    await elect("clear", board)
                    if optional is None:
                        await owner.opportunity()
                    evidence["stages"]["clear"]["optional"] = await drain_option()
                    before_stop = len(provider.calls)
                    await gate.control("stop")
                    await owner.opportunity()
                    evidence.update(stop=dict(reason=owner.stop_reason(), next=owner.current,
                                              before=before_stop, after=len(provider.calls),
                                              pending=bool(gate.ledger.pending())),
                                    final=[gate.grant.fingerprint, gate.ledger.report()["limit"]],
                                    external_calls=sum(len(lane.calls) for lane in gate.providers.values() if lane.external))
                evidence["replay"] = replay(self.control).checksum() == journal.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 95))
        finally:
            write(evidence)

    def test_full(self):
        self.exercise("full")

    def test_no_interoception(self):
        self.exercise("no_interoception")

    def test_no_broadcast(self):
        self.exercise("no_broadcast")

    def test_unknown_memory(self):
        self.exercise("unknown_memory")
