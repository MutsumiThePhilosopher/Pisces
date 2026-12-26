"""Read real process address-space changes through the signed Soma/H02 path."""
import asyncio
from dataclasses import replace
import json
import mmap
import os
from pathlib import Path
import resource
from unittest.mock import patch

from test_background_recovery import setup

from pisces_h01 import soma
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.dynamics_view import present, self_snapshot
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.self_model import elected_regulation

from .replay import ResearchFixture, config


PROTOCOL = json.loads(Path(__file__).with_name("process-memory-protocol.json").read_text())
METRICS = ("process_as_size", "process_as_limit", "process_as_headroom")


def independent_size():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmSize:"):
            amount, unit = line.partition(":")[2].split()
            if unit == "kB":
                return int(amount) * 1024
    raise ValueError("missing independent virtual size")


def independent_limit():
    for line in Path("/proc/self/limits").read_text().splitlines():
        if line.startswith("Max address space"):
            soft, _, unit = line.split(maxsplit=3)[-1].split()
            if unit == "bytes":
                return None if soft == "unlimited" else int(soft)
    raise ValueError("missing independent address-space limit")


def source_controls():
    with patch.object(soma, "open", side_effect=FileNotFoundError, create=True):
        missing_size = soma.host_readings()
    with patch.object(resource, "getrlimit", side_effect=OSError):
        missing_limit = soma.host_readings()
    with patch.object(resource, "getrlimit", return_value=(resource.RLIM_INFINITY, resource.RLIM_INFINITY)):
        infinite_limit = soma.host_readings()
    return {name: {key: readings.get(key) for key in METRICS}
            for name, readings in (("missing_size", missing_size), ("missing_limit", missing_limit),
                                   ("infinite_limit", infinite_limit))}


class ProcessMemoryTrials(ResearchFixture):
    def trial(self, arm):
        if not Path("/proc/self/status").exists() or not hasattr(resource, "RLIMIT_AS"):
            self.skipTest("Linux procfs and RLIMIT_AS required")
        inherited = resource.getrlimit(resource.RLIMIT_AS)
        scheduling = replace(config(arm)["scheduling"], self_lab=False)

        async def run():
            async with self.environment(arm, scheduling=scheduling) as (j, thread, gate, _):
                setup(j, thread)
                await gate.compiler.workspace.update()
                await gate.compiler.workspace.drain()
                sample_size = independent_size()
                limit = sample_size + PROTOCOL["test_capacity_bytes"]
                if inherited[0] != resource.RLIM_INFINITY:
                    limit = min(limit, inherited[0])
                if limit - sample_size < 4 * PROTOCOL["mapping_bytes"]:
                    self.skipTest("insufficient inherited virtual address space for the bounded mapping")
                interval_ms = self.control.cfg["sample_interval_seconds"] * 1000
                owner = (j.boot, j.epoch, j.grant)
                permits = gate.ledger.remaining()
                rows = []

                async def stage(name):
                    kernel_size, kernel_limit = independent_size(), independent_limit()
                    with self.open() as runtime:
                        ref = soma.sample(runtime, owner=owner)
                        sample = observed(runtime, owner=owner)
                    self.assertIsNotNone(sample)
                    self.assertEqual(sample["id"], ref)
                    self.assertIsNotNone(gate.dynamics.tick())
                    cursor = j.get("cursor", gate.dynamics.id, required=True)
                    model = cursor.data.get("self_model") or {}
                    packet, _ = present(gate, thread, {"synthetic"}, include_self=True)
                    rows.append(dict(
                        name=name, kernel_size=kernel_size, kernel_limit=kernel_limit,
                        sample=ref, signed={key: sample["readings"].get(key) for key in METRICS},
                        simulated=bool(sample["simulated"]),
                        model={key: model.get("metrics", {}).get(key) for key in METRICS},
                        view=packet.get("self_snapshot", {}).get("resource_readings"),
                        source_in_h02=ref in parents(j.events[cursor.ref], j.detail(cursor.ref)),
                        permits=gate.ledger.remaining(),
                        regulation=elected_regulation(gate.compiler.workspace) is not None,
                    ))
                    return model

                resource.setrlimit(resource.RLIMIT_AS, (limit, inherited[1]))
                try:
                    await stage("limited")
                    with mmap.mmap(-1, PROTOCOL["mapping_bytes"]):
                        self.clock.advance(1)
                        await stage("mapped_before_sample")
                        self.clock.advance(interval_ms)
                        await stage("mapped_after_sample")
                    self.clock.advance(interval_ms)
                    model = await stage("unmapped_after_sample")
                    controls = source_controls()
                finally:
                    resource.setrlimit(resource.RLIMIT_AS, inherited)
                await gate.compiler.workspace.update()
                await gate.compiler.workspace.drain()
                old_view = None
                if model:
                    historic = dict(model, metrics={key: item for key, item in model["metrics"].items()
                                                    if key not in METRICS})
                    old_view = self_snapshot(historic, thread)["resource_readings"]
                report = dict(arm=arm, stages=rows, original_limit=independent_limit(),
                              applied_limit=limit, restored=resource.getrlimit(resource.RLIMIT_AS)==inherited,
                              original_permits=permits, remaining_permits=gate.ledger.remaining(),
                              final_regulation=elected_regulation(gate.compiler.workspace) is not None,
                              provider_calls=sum(len(p.calls) for p in gate.providers.values()),
                              actions=len(j.items("action")), replay_matches=replay(self.control).checksum()==j.checksum(),
                              controls=controls, legacy_view=old_view)
            path = Path(os.environ["PISCES_SELF_TRACE"])
            with path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(report, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), timeout=90))

    def test_full(self):
        self.trial("full")

    def test_disabled(self):
        self.trial("no_interoception")
