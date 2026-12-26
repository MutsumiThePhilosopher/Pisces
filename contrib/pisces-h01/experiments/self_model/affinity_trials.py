"""Observe a real Linux affinity change through the existing signed H02 path."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

from pisces_h01 import soma
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.self_model import elected_regulation
from test_background_recovery import setup

from .replay import ResearchFixture, config


def proc_affinity_count():
    status = Path("/proc/thread-self/status").read_text()
    cpus = next(line.partition(":")[2].strip()
                for line in status.splitlines() if line.startswith("Cpus_allowed_list:"))
    count = 0
    for span in cpus.split(","):
        first, separator, last = span.partition("-")
        count += int(last) - int(first) + 1 if separator else 1
    return count


class AffinityTrials(ResearchFixture):
    def trial(self, arm):
        if not hasattr(os, "sched_getaffinity") or not Path("/proc/thread-self/status").is_file():
            self.skipTest("Linux affinity and independent thread status are required")
        original = os.sched_getaffinity(0)
        if len(original) < 2:
            self.skipTest("The initial thread mask needs at least two logical CPUs")
        schedule = replace(config(arm)["scheduling"], self_lab=False)
        self.assertEqual(proc_affinity_count(), len(original))

        async def run():
            async with self.environment(arm, scheduling=schedule) as (j, thread, gate, _):
                setup(j, thread)
                interval_ms = self.control.cfg["sample_interval_seconds"] * 1000
                owner = (j.boot, j.epoch, j.grant)
                budget_before = gate.ledger.remaining()
                rows = []

                async def stage(name):
                    host_count = proc_affinity_count()
                    with self.open() as runtime:
                        ref = soma.sample(runtime, owner=owner)
                        sample = observed(runtime, owner=owner)
                    self.assertIsNotNone(sample)
                    self.assertEqual(sample["id"], ref)
                    self.assertIsNotNone(gate.dynamics.tick())
                    cursor = j.get("cursor", gate.dynamics.id, required=True)
                    model = cursor.data.get("self_model", {})
                    await gate.compiler.workspace.update()
                    packet, proof = present(gate, thread, {"synthetic"}, include_self=True)
                    affinity = sample["readings"]["cpu_affinity"]
                    rows.append(dict(
                        stage=name, host_count=host_count, signed_count=affinity["value"],
                        captured_at=sample["ts"], sampled_at=j.clock(), sample=ref,
                        sensor=affinity["sensor"], signed_owner_verified=True,
                        simulated=bool(sample["simulated"]),
                        model_metric=model.get("metrics", {}).get("cpu_affinity"),
                        view_readings=packet.get("self_snapshot", {}).get("resource_readings"),
                        source_in_h02=ref in parents(j.events[cursor.ref], j.detail(cursor.ref)),
                        monitor_ref=proof["refs"][0],
                        requires_action_notice=elected_regulation(gate.compiler.workspace) is not None,
                        permits=gate.ledger.remaining(),
                    ))

                await stage("initial")
                try:
                    os.sched_setaffinity(0, {min(original)})
                    self.clock.advance(1)
                    await stage("narrowed_before_sample")
                    self.clock.advance(interval_ms)
                    await stage("narrowed_after_sample")
                finally:
                    os.sched_setaffinity(0, original)
                self.assertEqual(os.sched_getaffinity(0), original)
                self.clock.advance(interval_ms)
                await stage("restored_after_sample")
                report = dict(arm=arm, stages=rows, before_permits=budget_before,
                              after_permits=gate.ledger.remaining(),
                              provider_calls=sum(len(p.calls) for p in gate.providers.values()),
                              actions=len(j.items("action")), units=len(j.items("unit")),
                              signed_replay_matches=replay(j.control).checksum() == j.checksum(),
                              affinity_restored=True, sample_interval_ms=interval_ms)
                output = Path(os.environ["PISCES_AFFINITY_TRACE"])
                with output.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(report, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), timeout=90))

    def test_full_affinity_view(self):
        self.trial("full")

    def test_no_self_model_affinity_control(self):
        self.trial("no_interoception")
