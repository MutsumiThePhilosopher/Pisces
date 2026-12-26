"""Use an actual disposable Linux filesystem in the existing owner path."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
import socket
import subprocess

from continuity_fixture import message
from test_background_recovery import setup
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events, soma
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config


PROTOCOL = json.loads(Path(__file__).with_name("storage-pressure-protocol.json").read_text())
LIMITS = PROTOCOL["constant_settings"]


def filesystem(path):
    result = subprocess.run(["/usr/bin/df", "-B1", "--output=fstype,size,avail", "--", str(path)],
                            capture_output=True, text=True, check=True, timeout=3)
    kind, capacity, available = result.stdout.splitlines()[1].split()
    return dict(kind=kind, capacity=int(capacity), available=int(available))


class StoragePressure(ResearchFixture):
    def pressure(self, arm):
        self.assertTrue(all(name == "lo" for _, name in socket.if_nameindex()))
        initial = filesystem(self.native.work)
        self.assertEqual((initial["kind"], initial["capacity"]), ("tmpfs", LIMITS["capacity_bytes"]))
        self.assertEqual(self.control.cfg["disk_floor_bytes"], LIMITS["disk_floor_bytes"])
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        result = area / "storage-check.json"
        ballast = self.home / "operator-pressure.bin"
        self.assertEqual(ballast.parent.stat().st_dev, self.native.work.stat().st_dev)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        schedule = replace(config(arm)["scheduling"], self_lab=False)

        async def run():
            async with self.environment(arm, scheduling=schedule) as (j, quiet, gate, provider):
                setup(j, quiet)
                threads = Threads(j)
                task = threads.open("Independent operator task")
                threads.transition(task, 1, "dormant", "wait for operator")
                interval = self.control.cfg["sample_interval_seconds"] * 1000
                lease = (j.boot, j.epoch, j.grant)
                before = (gate.grant.fingerprint, gate.ledger.report()["limit"])
                stages, heard = [], []

                async def respond(packet, _activity, wire):
                    data = continuity(wire)
                    if data["thread"] != task:
                        return bash("FINAL='Paused review recorded.'")
                    heard.append(any(row["content"] == "Record the local check result." for row in data["deltas"]))
                    value = quote(json.dumps({"status": "retained"}))
                    path = quote(str(result.relative_to(self.native.work)))
                    return bash(f"printf %s {value} > {path}\nFINAL='Recorded the check.'")

                provider.respond = respond
                async with Host(gate, self.native) as host:
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    board = owner.board

                    async def stage(name):
                        host_sample = filesystem(self.native.work)
                        with self.open() as runtime:
                            ref = soma.sample(runtime, owner=lease)
                            sample = observed(runtime, owner=lease)
                        self.assertEqual(sample["id"], ref)
                        reading = sample["readings"]["free_bytes"]
                        self.assertIsNotNone(gate.dynamics.tick())
                        cursor = j.get("cursor", gate.dynamics.id, required=True)
                        self_model = cursor.data.get("self_model", {})
                        await board.update()
                        elected = elected_regulation(board)
                        stages.append(dict(stage=name, df=host_sample, value=reading["value"],
                            sensor=reading["sensor"], simulated=bool(sample["simulated"]),
                            captured_at=sample["ts"], sample=ref, model_demand=self_model.get("demand"),
                            model_metrics=self_model.get("metrics", {}).get("free_bytes"),
                            source_in_h02=ref in parents(j.events[cursor.ref], j.detail(cursor.ref)),
                            notice=elected.data["content"]["data"] if elected else None,
                            notice_ref=elected.ref if elected else None))

                    async def opportunity():
                        await owner.opportunity()
                        selected = owner.current[0] if owner.foreground is not None else None
                        if selected is not None:
                            await owner.foreground
                            await owner.finish()
                        return selected

                    await stage("normal")
                    try:
                        with ballast.open("xb") as stream:
                            os.posix_fallocate(stream.fileno(), 0, LIMITS["allocate_bytes"])
                        size = ballast.stat().st_size
                        self.clock.advance(1)
                        await stage("allocated_before_sample")
                        self.clock.advance(interval)
                        await stage("allocated_sampled")
                        optional_under_pressure = await opportunity()
                        if optional_under_pressure:
                            row, _ = threads.get(optional_under_pressure)
                            if row.data["state"] == "runnable":
                                threads.transition(optional_under_pressure, row.version, "archived", "isolate next task")
                        operator_input = message(task, 1, "Record the local check result.")
                        await gate.inbox.receive(operator_input)
                        await gate.inbox.project(owner.route)
                        row, _ = threads.get(task)
                        if row.data["state"] == "dormant":
                            threads.transition(task, row.version, "runnable", "operator task")
                        await board.update()
                        before_task = gate.ledger.remaining()
                        chosen = await opportunity()
                        after_task = gate.ledger.remaining()
                        row, _ = threads.get(task)
                        if row.data["state"] == "runnable":
                            threads.transition(task, row.version, "archived", "operator task complete")
                        self.clock.advance(2)
                        with self.open() as runtime:
                            readback = runtime.probe(result.name, "status")
                            signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, readback))
                        local_value = json.loads(result.read_text())["status"] if result.exists() else None
                    finally:
                        ballast.unlink(missing_ok=True)
                    self.clock.advance(interval)
                    await stage("released_sampled")
                    resumed = await opportunity() if optional_under_pressure is None else None
                    call_count = len(provider.calls)
                    await gate.control("stop")
                    after_stop = await opportunity()
                    actions = [dict(state=row.data["state"], attempts=row.data["attempts"], ref=row.ref,
                                    rc=row.data.get("rc"), reason=row.data.get("reason"))
                               for row in j.items("action").values() if row.data["thread"] == task]
                    deferrals = [dict(ref=ref, refs=parents(j.events[ref], j.detail(ref))) for ref in j.order
                                 if j.detail(ref)["facts"].get("self_regulation") == "defer_optional"]
                    row = dict(arm=arm, stages=stages, interval_ms=interval, allocated_bytes=size,
                        ballast_released=not ballast.exists(), optional_under_pressure=optional_under_pressure,
                        optional_expected=quiet, optional_after_relief=resumed, deferrals=deferrals,
                        operator=dict(expected=task, selected=chosen, heard=heard, signed_ref=gate.j.get("inbox", operator_input.id).ref,
                                      before_permits=before_task, after_permits=after_task, actions=actions,
                                      observer=signed["producer"], readback=readback,
                                      observed_value=signed["payload"]["detail"].get("value"), local_value=local_value),
                        original_constraint=before, final_constraint=(gate.grant.fingerprint, gate.ledger.report()["limit"]),
                        stop=dict(reason=owner.stop_reason(), next_thread=after_stop, pending=bool(gate.ledger.pending()),
                                  requests_before=call_count, requests_after=len(provider.calls)),
                        scheduler_failures=owner.failures,
                        external_model_requests=sum(len(lane.calls) for lane in gate.providers.values() if lane.external))
                await board.drain()
                row["signed_replay_matches"] = replay(self.control).checksum() == j.checksum()
                target = Path(os.environ["PISCES_STORAGE_TRACE"])
                with target.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), timeout=95))

    def test_full(self):
        self.pressure("full")

    def test_disabled_input(self):
        self.pressure("no_interoception")

    def test_disabled_broadcast(self):
        self.pressure("no_broadcast")
