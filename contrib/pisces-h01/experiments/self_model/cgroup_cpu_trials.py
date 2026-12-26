"""Compare actual scoped CPU observations with independent kernel reads."""
import asyncio
from dataclasses import replace
import os
from pathlib import Path
from unittest.mock import patch

from test_background_recovery import setup

from pisces_h01 import soma, soma_cgroup
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.dynamics_view import present, self_snapshot
from pisces_h01.continuity.journal import parents, replay

from .replay import ResearchFixture, config, write
from .score_cgroup_cpu import CEILING, NAMES, PERIODS, QUOTA, USAGE


ROOT = Path("/sys/fs/cgroup")


def cpu_stat():
    rows = dict(line.split() for line in (ROOT / "cpu.stat").read_text().splitlines())
    return {USAGE: int(rows["usage_usec"]), PERIODS: int(rows["nr_throttled"])}


class CgroupCPUTrials(ResearchFixture):
    def actual(self, arm):
        if Path("/proc/self/cgroup").read_text().strip() != "0::/" or not (ROOT / "cpu.max").is_file():
            self.skipTest("requires the writable-affinity CPU fixture and a visible kernel cgroup")
        quota, period = (ROOT / "cpu.max").read_text().split()
        initial = os.sched_getaffinity(0)
        if quota == "max" or len(initial) < 2 or int(quota) <= int(period):
            self.skipTest("requires a finite quota larger than one CPU and an affinity mask larger than one")

        async def run():
            scheduling = replace(config(arm)["scheduling"], self_lab=False)
            async with self.environment(arm, scheduling=scheduling) as (journal, thread, gate, provider):
                setup(journal, thread)
                owner = journal.boot, journal.epoch, journal.grant
                before_permits = gate.ledger.remaining()
                phases = []
                try:
                    for phase, mask in (("native_affinity", initial), ("one_cpu", {min(initial)}),
                                        ("restored", initial)):
                        os.sched_setaffinity(0, mask)
                        independent_affinity = len(os.sched_getaffinity(0))
                        independent_quota = list(map(int, (ROOT / "cpu.max").read_text().split()))
                        before = cpu_stat()
                        self.clock.advance(5)
                        with self.open() as runtime:
                            ref = soma.sample(runtime, force=True, owner=owner)
                            signed = observed(runtime, owner=owner)
                        after = cpu_stat()
                        self.assertIsNotNone(signed)
                        self.assertEqual(signed["id"], ref)
                        self.assertIsNotNone(gate.dynamics.tick())
                        cursor = journal.get("cursor", gate.dynamics.id, required=True)
                        model = cursor.data.get("self_model")
                        metrics = model["metrics"] if model else {}
                        packet, _ = present(gate, thread, {"synthetic"}, include_self=True)
                        visible = (packet.get("self_snapshot") or {}).get("resource_readings", {})
                        older_readings = set()
                        if model:
                            old = dict(model, metrics={k: v for k, v in metrics.items() if k not in NAMES})
                            older_readings = set(self_snapshot(old, thread)["resource_readings"])
                        cited = ref in parents(journal.events[cursor.ref], journal.detail(cursor.ref))
                        phases.append(dict(phase=phase, affinity=independent_affinity, cpu_max=independent_quota,
                                           before=before, after=after, ref=ref, simulated=bool(signed["simulated"]),
                                           sampled={k: signed["readings"].get(k, {}).get("value") for k in NAMES},
                                           model={k: metrics[k] for k in NAMES if k in metrics}, visible=visible,
                                           passive_sample_reference=cited,
                                           source_in_h02=bool(QUOTA in metrics and cited and metrics[QUOTA]["source"]==ref),
                                           older_view_has_new_readings=bool(older_readings.intersection(NAMES))))
                finally:
                    os.sched_setaffinity(0, initial)
                write(dict(kind="actual", arm=arm, phases=phases, before_permits=before_permits,
                           after_permits=gate.ledger.remaining(), replay=replay(self.control).checksum()==journal.checksum(),
                           requests=len(provider.calls), actions=len(journal.items("action"))))

        asyncio.run(asyncio.wait_for(run(), timeout=90))

    def test_full(self):
        self.actual("full")

    def test_disabled(self):
        self.actual("no_interoception")

    def test_hierarchy(self):
        mount = self.home / "cpu scope"
        parent = mount / "group"
        leaf = parent / "worker"
        leaf.mkdir(parents=True)
        membership, mounts = self.home / "member", self.home / "mountinfo"
        escaped = str(mount).replace(" ", r"\040")
        mounts.write_text(f"6 5 0:99 /scope {escaped} ro,nosuid - cgroup2 cgroup2 rw\n")
        membership.write_text("0::/scope/group/worker\n")
        stat = leaf / "cpu.stat"
        stat.write_text("usage_usec 123456\nnr_throttled 42\n")
        collect = getattr(soma_cgroup, "resource_readings", soma_cgroup.memory_readings)
        quotas = {}
        with patch.multiple(soma_cgroup, SELF_CGROUP=membership, SELF_MOUNTINFO=mounts):
            def set_values(case, leaf_value, group_value, root_value):
                for path, value in zip((leaf, parent, mount), (leaf_value, group_value, root_value), strict=True):
                    target = path / "cpu.max"
                    if value is None:
                        target.unlink(missing_ok=True)
                    else:
                        target.write_text(value + "\n")
                readings = collect()
                quotas[case] = readings.get(QUOTA, {}).get("value")
                return readings

            set_values("parent_tighter", "200000 100000", "75000 50000", "max 100000")
            set_values("leaf_tighter", "12501 20000", "75000 50000", "max 100000")
            set_values("all_unlimited", "max 100000", "max 100000", "max 100000")
            missing = set_values("missing_parent", "75000 50000", None, "max 100000")
            set_values("malformed_period", "50000 0", "max 100000", "max 100000")
            set_values("visible_root_missing", "12501 20000", "75000 50000", None)
            stat.write_text("usage_usec 123456\nusage_usec 1\nnr_throttled 42\n")
            duplicate = collect().get(USAGE, {})
            (mount / "cpu.max").write_text("max 100000\n")
            read = soma_cgroup.read
            sequence = iter((b"0::/scope/group/worker\n", b"0::/scope/group/changed\n"))

            def moving(path, cap):
                return next(sequence) if path == membership else read(path, cap)

            with patch.object(soma_cgroup, "read", side_effect=moving):
                moved = collect()
                quotas["membership_changed"] = moved.get(QUOTA, {}).get("value")

        write(dict(kind="hierarchy", quotas=quotas, missing_parent_usage=missing.get(USAGE, {}).get("value"),
                   duplicate_usage_unknown=duplicate.get("error") == "unknown",
                   moved_all_unknown=all(moved.get(name) == {"error": "unknown"} for name in (QUOTA, USAGE, PERIODS))))
