"""Keep the disk advice current at the first native presentation boundary."""
import asyncio
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
import socket
import time
from unittest.mock import patch
from uuid import uuid4

from test_managed_native import bash, until
from test_workspace import continuity

from pisces_h01 import budget, events, soma
from pisces_h01.codec import Rejected
from pisces_h01.soma_cgroup import METRICS as CGROUP_SENSORS
from pisces_h01.continuity.cognitiond import Cognition, needs_reconciliation
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import CGROUP_HEADROOM, CGROUP_MARGIN, elected_regulation
from pisces_h01.continuity.stage import verified_publication

from .replay import ResearchFixture, config, write
from .storage_pressure_trials import LIMITS, filesystem


CGROUP = json.loads(Path(__file__).with_name("cgroup-choice-protocol.json").read_text())["values_bytes"]
CLOCK = json.loads(Path(__file__).with_name("clock-advisory-presentation-protocol.json").read_text())


class AdvisoryFixture(ResearchFixture):
    notice_kind = "storage_margin"
    wall_correction = False

    def trial(self, arm, *, reelection=None, check_stop_settlement=False, source_refresh=None):
        self.assertEqual({name for _, name in socket.if_nameindex()}, {"lo"})
        fs = filesystem(self.native.work)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", LIMITS["capacity_bytes"]))
        floor = self.control.cfg["disk_floor_bytes"]
        self.assertEqual(floor, LIMITS["disk_floor_bytes"])
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        output = area / "storage-advisory.json"
        path = quote(str(output.relative_to(self.native.work)))
        ballast = self.home / "operator-pressure.bin"
        self.assertEqual(ballast.parent.stat().st_dev, self.native.work.stat().st_dev)
        simulated = self.notice_kind == CGROUP_MARGIN
        interval = 1000 * self.control.cfg["sample_interval_seconds"]
        before_reelection = reelection is not None and arm == "superseded_before_send"
        stop_reason = {"scoped_stop": "stop", "scoped_pause": "pause"}.get(reelection)

        async def run():
            scoped = bool(reelection and reelection.startswith("scoped"))
            schedule = replace(config("full")["scheduling"], self_lab=False, common_projection=scoped)
            monotonic = time.monotonic if self.wall_correction else None
            async with self.environment("full", scheduling=schedule, calls=8, monotonic=monotonic) as (j, thread, gate, provider):
                grant = gate.grant.fingerprint
                owner = (j.boot, j.epoch, j.grant)
                reserve = budget.reserve_packet
                mirror = Host.before
                reserved, carried = [], []
                recovery = None
                correction = None
                refresh = None
                resumed = None
                stopped_before_response = False
                refreshed = asyncio.Event()
                release_response = asyncio.Event()

                def elapsed_ms():
                    return int((j.monotonic() - j.zero) * 1000)

                def sample(*, relieved=False, force=True, sample_owner=owner, memory_visible=True):
                    self.clock.advance(3)
                    sensor_control = nullcontext()
                    if simulated:
                        room = CGROUP["roomy_headroom" if relieved else "exhausted_headroom"]
                        limit = CGROUP["limit"]
                        injected = dict(cgroup_memory_visible_limit=limit, cgroup_memory_current=limit-room,
                                        cgroup_memory_visible_headroom=room)
                        host_readings = soma.host_readings
                        reads = {name: dict(value=amount, sensor=CGROUP_SENSORS[name]) for name, amount in injected.items()}
                        if not memory_visible:
                            reads[CGROUP_HEADROOM] = {"error": "unknown"}
                        sensor_control = patch.object(soma, "host_readings", lambda: host_readings() | reads)
                    with sensor_control, self.open() as runtime:
                        ref = soma.sample(runtime, owner=sample_owner, force=force)
                        signed = observed(runtime, owner=sample_owner)
                    actual = signed["readings"]["free_bytes"]
                    independent = filesystem(self.native.work)["available"]
                    self.assertEqual((ref, signed["id"], signed["simulated"], actual["sensor"]),
                                     (ref, ref, False, "statvfs"))
                    self.assertLessEqual(abs(actual["value"] - independent), LIMITS["maximum_measurement_difference_bytes"])
                    result = dict(ref=ref, free=actual["value"], independent=independent)
                    if source_refresh:
                        result.update(at=signed["ts"], sensor=actual["sensor"],
                                      owner_matches=signed["readings"]["sample_owner"]["value"] == list(owner))
                    if self.wall_correction:
                        result.update(ts=signed["ts"], eligible=signed["id"], elapsed_ms=elapsed_ms())
                    if simulated:
                        self.assertEqual(signed["readings"][CGROUP_HEADROOM], reads[CGROUP_HEADROOM])
                        result["headroom"] = reads[CGROUP_HEADROOM].get("value")
                        if source_refresh:
                            result["headroom_sensor"] = reads[CGROUP_HEADROOM].get("sensor")
                    return result

                def relieve():
                    nonlocal recovery, correction
                    if source_refresh == "steady":
                        recovery = sample()
                        return
                    if source_refresh == "other_owner":
                        recovery = sample(sample_owner=(str(uuid4()), owner[1], owner[2]))
                        return
                    if source_refresh == "unknown":
                        recovery = sample(memory_visible=False)
                        return
                    if source_refresh == "critical":
                        additional = filesystem(self.native.work)["available"] - floor // 2
                        with ballast.open("ab") as stream:
                            os.posix_fallocate(stream.fileno(), ballast.stat().st_size, additional)
                        recovery = sample()
                        return
                    if not simulated:
                        ballast.unlink()
                    if self.wall_correction:
                        before = self.clock()
                        after = self.clock.advance(-CLOCK["rollback_intervals"] * interval)
                        with self.open() as runtime:
                            cached = soma.latest(runtime.db)
                            eligible = observed(runtime, owner=owner)
                        correction = dict(before=before, after=after, latest=cached["id"],
                                          eligible=eligible["id"] if eligible else None,
                                          elapsed_ms=elapsed_ms(), independent=filesystem(self.native.work)["available"])
                    else:
                        recovery = sample(relieved=True)
                        self.assertGreater(recovery["free"], 4 * floor)

                def notice(wire):
                    cards = continuity(wire).get("image_workspace", ())
                    matches = [card["body"]["sample"] for card in cards
                               if card["kind"] == "self_regulation" and card["body"]["need"] == self.notice_kind]
                    return matches[0] if matches else None

                def mirrored(directory, controls, packet):
                    ticket = reserve(directory, controls, packet)
                    reserved.append(dict(request=packet.envelope["request"], notice=notice(packet.validate(provider.profile))))
                    if len(reserved) == 1 and arm == "superseded_before_send" and not before_reelection:
                        relieve()
                    return ticket

                async def refresh_board():
                    nonlocal refresh, recovery
                    previous = j.get("cursor", "board", required=True)
                    advisory, = previous.data["selected"]
                    relieve()
                    recovery = sample(relieved=True, force=False)
                    self.assertIsNotNone(gate.dynamics.tick())
                    await board.update()
                    current = j.get("cursor", "board", required=True)
                    refresh = dict(previous=previous.ref, current=current.ref, advisory=advisory,
                                   selected_before=previous.data["selected"], selected_after=current.data["selected"],
                                   advisory_current=bool(elected_regulation(board)), scoped=scoped)
                    if stop_reason:
                        refreshed.set()
                        await release_response.wait()

                async def during_mirror(host, packet):
                    ticket = await mirror(host, packet)
                    if len(reserved) == 1:
                        await refresh_board()
                    return ticket

                async def respond(packet, _activity, wire):
                    shown = notice(wire)
                    carried.append(dict(request=packet.envelope["request"], notice=shown))
                    if len(carried) == 1 and arm == "superseded_after_present":
                        if reelection:
                            await refresh_board()
                        else:
                            relieve()
                    value = quote(json.dumps({"seen": "low" if shown else "ordinary"}))
                    return bash(f"printf '%s' {value} > {path}\nFINAL='Recorded the check.'")

                if not simulated:
                    with ballast.open("xb") as stream:
                        os.posix_fallocate(stream.fileno(), 0, LIMITS["allocate_bytes"])
                host_hook = patch.object(Host, "before", during_mirror) if before_reelection else nullcontext()
                async with AsyncExitStack() as fixtures:
                    fixtures.enter_context(host_hook)
                    host = await fixtures.enter_async_context(Host(gate, self.native))
                    lower = sample()
                    if simulated:
                        self.assertGreater(lower["free"], 4 * floor)
                    else:
                        self.assertLess(floor, lower["free"])
                        self.assertLessEqual(lower["free"], 4 * floor)
                    self.assertIsNotNone(gate.dynamics.tick())
                    board = gate.compiler.workspace
                    await board.update()
                    elected = elected_regulation(board)
                    self.assertIsNotNone(elected)
                    self.assertEqual(elected.data["content"]["data"]["sample"], lower["ref"])
                    provider.respond = respond
                    with patch.object(budget, "reserve_packet", mirrored):
                        if stop_reason:
                            task = asyncio.create_task(host.step(thread))
                            try:
                                await until(lambda: refreshed.is_set() or task.done(), seconds=10)
                                self.assertTrue(refreshed.is_set())
                                await gate.control(stop_reason, "monolith" if stop_reason == "stop" else None)
                                stopped_before_response = bool(gate.controls.status("monolith"))
                            finally:
                                release_response.set()
                                first = await task
                        else:
                            first = await host.step(thread)
                        request = reserved[0]["request"]
                        if stopped_before_response:
                            # Native stop can return before the cancelled provider settles.
                            await until(lambda: j.get("unit", request, required=True).data["receipt"] is not None,
                                        seconds=5)
                        origin = j.get("unit", request, required=True).data
                        if correction and recovery is None:
                            recovery = sample(relieved=True, force=False)
                        if not stopped_before_response and not carried and origin["accounting"] == "withdrawn":
                            if before_reelection:
                                cognition = Cognition(host)
                                host.authorize = cognition.authorize
                                await cognition.opportunity()
                                if cognition.foreground is not None:
                                    focus = j.get("runtime", gate.grant.id, required=True)
                                    resumed = dict(ref=focus.ref, kind=j.events[focus.ref]["kind"],
                                                   thread=cognition.current[0])
                                    await cognition.foreground
                                    await cognition.finish()
                            else:
                                await host.step(thread)
                    first_result = dict(request=request, presented=bool(origin.get("presented")),
                                        accounting=origin["accounting"], calls=origin["receipt"]["calls"],
                                        reason=origin["receipt"]["reason"], actions=len(first.jobs))
                    actions = [row.data for row in j.items("action").values()]
                    publications = sum(bool(verified_publication(action)) for action in actions)
                    self.clock.advance(3)
                    with self.open() as runtime:
                        ref = runtime.probe(output.name, "seen")
                        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    count = len(provider.calls)
                    if not stopped_before_response:
                        await gate.control("stop", "monolith")
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    evidence = dict(arm=arm, low=lower, relief=recovery, reserved=reserved, carried=carried,
                                    original=first_result, publications=publications, actions=len(actions),
                                    observed=event["payload"]["detail"].get("value"), observer=event["producer"],
                                    observation_ref=ref, grant_unchanged=gate.grant.fingerprint == grant,
                                    pending=bool(gate.ledger.pending()), calls_after_stop=len(provider.calls)-count,
                                    replay_matches=replay(self.control).checksum()==j.checksum(), external_calls=0)
                    if self.wall_correction:
                        evidence.update(correction=correction, floor=floor, interval=interval, wire_calls=count)
                    if source_refresh:
                        evidence.update(arm=source_refresh, floor=floor,
                                        measurement_tolerance=LIMITS["maximum_measurement_difference_bytes"])
                    if reelection:
                        evidence.update(variant=reelection, reelection=refresh,
                                        stopped_before_response=stopped_before_response)
                    if before_reelection:
                        evidence.update(permits_used=gate.ledger.report()["used"],
                                        mirror_permits_used=budget.snapshot(self.control.directory)["calls_used"],
                                        thread=thread, resumed=resumed)
                    if check_stop_settlement:
                        cold = Journal(self.control, clock=self.clock, monotonic=time.monotonic)
                        cold.refresh()
                        terminal = cold.get("unit", request, required=True)
                        control_ref = next(ref for ref in reversed(cold.order)
                                           if cold.events[ref]["kind"] == "runtime.control")
                        receipt = {k: terminal.data["receipt"][k] for k in (
                            "reason", "calls", "usage", "activity_hash", "harness_end", "remote_end")}
                        evidence["cold_stop"] = dict(
                            control=gate.controls.status("monolith"), control_ref=control_ref,
                            control_precedes_terminal=cold.events[control_ref]["seq"] < cold.events[terminal.ref]["seq"],
                            terminal_kind=cold.events[terminal.ref]["kind"], receipt=receipt,
                            replay_matches=cold.checksum() == j.checksum(), needs_reconciliation=needs_reconciliation(cold))
                    write(evidence)
        asyncio.run(asyncio.wait_for(run(), timeout=95))


class StorageAdvisoryPresentation(AdvisoryFixture):
    def test_fresh(self):
        self.trial("fresh")

    def test_superseded_before_send(self):
        self.trial("superseded_before_send")

    def test_superseded_after_present(self):
        self.trial("superseded_after_present")


class CgroupAdvisoryPresentation(StorageAdvisoryPresentation):
    notice_kind = CGROUP_MARGIN


class SteadyDiskAdvisory(AdvisoryFixture):
    def test_steady(self):
        self.trial("superseded_before_send", source_refresh="steady")

    def test_recovered(self):
        self.trial("superseded_before_send", source_refresh="recovered")

    def test_other_owner(self):
        self.trial("superseded_before_send", source_refresh="other_owner")

    def test_critical(self):
        self.trial("superseded_before_send", source_refresh="critical")


class SteadyCgroupAdvisory(AdvisoryFixture):
    notice_kind = CGROUP_MARGIN

    def test_steady(self):
        self.trial("superseded_before_send", source_refresh="steady")

    def test_recovered(self):
        self.trial("superseded_before_send", source_refresh="recovered")

    def test_unknown(self):
        self.trial("superseded_before_send", source_refresh="unknown")

    def test_other_owner(self):
        self.trial("superseded_before_send", source_refresh="other_owner")


class ClockRollbackAdvisoryPresentation(StorageAdvisoryPresentation):
    wall_correction = True


class ClockRollbackAdvisoryReelection(AdvisoryFixture):
    wall_correction = True

    def test_common(self):
        self.trial("superseded_after_present", reelection="common")

    def test_scoped(self):
        self.trial("superseded_after_present", reelection="scoped")

    def test_scoped_stop(self):
        self.trial("superseded_after_present", reelection="scoped_stop")


class ClockRollbackAdvisoryUnsent(AdvisoryFixture):
    wall_correction = True

    def test_common(self):
        self.trial("superseded_before_send", reelection="common")

    def test_scoped(self):
        self.trial("superseded_before_send", reelection="scoped")

    def test_scoped_stop(self):
        self.trial("superseded_before_send", reelection="scoped_stop")


class LocalStopSettlement(AdvisoryFixture):
    wall_correction = True

    def test_role_stop(self):
        self.trial("superseded_before_send", reelection="scoped_stop", check_stop_settlement=True)

    def test_owner_pause(self):
        self.trial("superseded_before_send", reelection="scoped_pause", check_stop_settlement=True)
