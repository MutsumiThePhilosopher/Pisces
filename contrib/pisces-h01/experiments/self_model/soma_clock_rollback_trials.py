"""Reobserve actual free space after a controlled backward wall correction."""
from dataclasses import replace
import os
import socket
import time

from continuity_fixture import AsyncCase, invoke

from pisces_h01 import soma
from pisces_h01.codec import Rejected, millis
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import Journal, parents, replay
from pisces_h01.continuity.self_model import elected_regulation

from .replay import config, write
from .storage_pressure_trials import LIMITS, filesystem


class SomaClockRollback(AsyncCase):
    def test_backward_wall_correction_resamples_real_storage(self):
        self.assertEqual({name for _, name in socket.if_nameindex()}, {"lo"})
        self.clock.t = millis()
        monotonic = time.monotonic
        control = self.control
        floor = control.cfg["disk_floor_bytes"]
        interval = control.cfg["sample_interval_seconds"] * 1000
        scope = filesystem(self.native.work)
        self.assertEqual((scope["kind"], scope["capacity"], floor),
                         ("tmpfs", LIMITS["capacity_bytes"], LIMITS["disk_floor_bytes"]))
        ballast = self.home / "clock-fixture.bin"
        self.assertEqual(ballast.parent.stat().st_dev, self.native.work.stat().st_dev)

        async def run(journal, thread, gate, provider):
            owner = (journal.boot, journal.epoch, journal.grant)
            policy = gate.grant.fingerprint
            stages = []

            async def sample(label):
                actual = filesystem(self.native.work)["available"]
                with self.open() as runtime:
                    ref = soma.sample(runtime, owner=owner)
                    stored = soma.latest(runtime.db)
                    eligible = observed(runtime, owner=owner)
                self.assertEqual(ref, stored["id"])
                self.assertIsNotNone(gate.dynamics.tick())
                cursor = journal.get("cursor", gate.dynamics.id, required=True)
                model = cursor.data["self_model"]
                await gate.compiler.workspace.update()
                notice = elected_regulation(gate.compiler.workspace)
                stages.append(dict(stage=label, reading=stored["readings"]["free_bytes"]["value"],
                                   sensor=stored["readings"]["free_bytes"]["sensor"],
                                   sample=ref, ts=stored["ts"], now=self.clock(), independent=actual,
                                   elapsed_ms=journal.events[cursor.ref]["elapsed_ms"],
                                   eligible=eligible["id"] if eligible else None, source=model["sample"],
                                   has_parent=ref in parents(journal.events[cursor.ref], journal.detail(cursor.ref)),
                                   notice=notice.data["content"]["data"] if notice else None))

            await sample("initial_roomy")
            with ballast.open("xb") as stream:
                os.posix_fallocate(stream.fileno(), 0, LIMITS["allocate_bytes"])
            try:
                self.clock.advance(interval // 2)
                await sample("pressure_during_cooldown")
                self.clock.advance(-2 * interval)
                await sample("wall_rollback_under_pressure")
            finally:
                ballast.unlink()
            self.clock.advance(interval // 2)
            await sample("released_during_cooldown")
            self.clock.advance(interval - interval // 2)
            await sample("released_after_interval")

            await gate.control("stop", "monolith")
            with self.assertRaises(Rejected):
                await gate.submit(invoke(thread))
            await gate.compiler.workspace.drain()
            write(dict(stages=stages, floor=floor, interval=interval, grant_unchanged=gate.grant.fingerprint == policy,
                       permits_used=gate.ledger.report()["used"], actions=len(journal.items("action")),
                       provider_calls=len(provider.calls), pending=bool(gate.ledger.pending()),
                       stopped=bool(gate.controls.status("monolith")), replay_matches=replay(control).checksum()==journal.checksum()))

        cfg = config("full")
        cfg["scheduling"] = replace(cfg["scheduling"], self_lab=False)
        self.drive(run, journal=Journal(control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic), duration=600000, **cfg)
