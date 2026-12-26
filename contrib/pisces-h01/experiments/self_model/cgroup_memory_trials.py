"""Check actual and fixture cgroup memory through the existing Soma/H02 route."""
import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_background_recovery import setup

from pisces_h01 import soma, soma_cgroup
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.dynamics_view import present, self_snapshot
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.self_model import elected_regulation

from .replay import ResearchFixture, config, write


NAMES = tuple(soma_cgroup.METRICS)
MIB = 1024 * 1024
CGROUP_ROOT = Path("/sys/fs/cgroup")


class CgroupMemoryTrials(ResearchFixture):
    def actual(self, arm):
        member = Path("/proc/self/cgroup").read_text().strip()
        # Independently read the known single visible kernel cgroup in this lab.
        if member != "0::/" or not (CGROUP_ROOT / "memory.max").is_file():
            self.skipTest("actual fixture requires a finite cgroup v2 at namespace root")
        maximum = (CGROUP_ROOT / "memory.max").read_text().strip()
        if maximum == "max":
            self.skipTest("actual fixture requires a finite cgroup limit")
        limit = int(maximum)

        async def run():
            scheduling = replace(config(arm)["scheduling"], self_lab=False)
            async with self.environment(arm, scheduling=scheduling) as (journal, thread, gate, provider):
                setup(journal, thread)
                await gate.compiler.workspace.update()
                await gate.compiler.workspace.drain()
                initial_permits = gate.ledger.remaining()
                owner = (journal.boot, journal.epoch, journal.grant)
                before = int((CGROUP_ROOT / "memory.current").read_text())
                with self.open() as runtime:
                    ref = soma.sample(runtime, force=True, owner=owner)
                    signed = observed(runtime, owner=owner)
                after = int((CGROUP_ROOT / "memory.current").read_text())
                self.assertIsNotNone(signed)
                self.assertEqual(signed["id"], ref)
                self.assertIsNotNone(gate.dynamics.tick())
                cursor = journal.get("cursor", gate.dynamics.id, required=True)
                model = cursor.data.get("self_model") or {}
                packet, _ = present(gate, thread, {"synthetic"}, include_self=True)
                historic = None
                if model:
                    old = dict(model, metrics={key: item for key, item in model["metrics"].items() if key not in NAMES})
                    historic = self_snapshot(old, thread)["resource_readings"]
                view = packet.get("self_snapshot", {}).get("resource_readings")
                write(dict(kind="actual", arm=arm, sample=ref, simulated=bool(signed["simulated"]),
                           independent_limit=limit, independent_current=[before, after],
                           signed={name: signed["readings"].get(name) for name in NAMES},
                           model={name: model.get("metrics", {}).get(name) for name in NAMES},
                           view=view, historic=historic,
                           source_in_h02=ref in parents(journal.events[cursor.ref], journal.detail(cursor.ref)),
                           permits=[initial_permits, gate.ledger.remaining()],
                           regulation=elected_regulation(gate.compiler.workspace) is not None,
                           requests=len(provider.calls), actions=len(journal.items("action")),
                           replay=replay(self.control).checksum() == journal.checksum()))

        asyncio.run(asyncio.wait_for(run(), 90))

    def test_full(self):
        self.actual("full")

    def test_disabled(self):
        self.actual("no_interoception")

    def test_hierarchy_and_missing_sources(self):
        mount = self.home / "cgroup view"
        parent = mount / "group"
        leaf = parent / "worker"
        leaf.mkdir(parents=True)
        membership = self.home / "membership"
        mounts = self.home / "mountinfo"
        membership.write_text("0::/scope/group/worker\n")
        escaped = str(mount).replace(" ", r"\040")
        mounts.write_text(f"6 5 0:99 /scope {escaped} ro,nosuid - cgroup2 cgroup2 rw\n")

        def value(path, name, amount):
            (path / name).write_text(f"{amount}\n")

        states = {}
        with patch.multiple(soma_cgroup, SELF_CGROUP=membership, SELF_MOUNTINFO=mounts):
            def check(name):
                readings = soma_cgroup.memory_readings()
                states[name] = {key: readings[key].get("value") for key in NAMES}

            value(leaf, "memory.current", 100 * MIB)
            value(leaf, "memory.max", 400 * MIB)
            value(parent, "memory.current", 490 * MIB)
            value(parent, "memory.max", 512 * MIB)
            value(mount, "memory.max", "max")
            check("ancestor_headroom")
            value(leaf, "memory.max", "max")
            check("local_unlimited")
            value(parent, "memory.max", "max")
            check("all_unlimited")
            (parent / "memory.max").unlink()
            value(leaf, "memory.max", 400 * MIB)
            check("missing_ancestor")
            value(parent, "memory.max", 512 * MIB)
            (parent / "memory.current").unlink()
            check("missing_current")
            value(parent, "memory.current", 513 * MIB)
            check("above_limit")
            (mount / "memory.max").unlink()
            check("missing_subtree_root_max")
            value(mount, "memory.max", "max")
            kernel_read = soma_cgroup.read
            memberships = iter((b"0::/scope/group/worker\n", b"0::/scope/group/replaced\n"))

            def read_during_move(path, cap):
                return next(memberships) if path == membership else kernel_read(path, cap)

            with patch.object(soma_cgroup, "read", side_effect=read_during_move):
                check("membership_changed")
            membership.write_text("4:memory:/scope/group/worker\n")
            check("no_unified_scope")
        write(dict(kind="hierarchy_fixture", states=states))
