"""Actual signed Soma sample and H02 owner, controlled sensor interventions."""
from dataclasses import replace
from unittest.mock import patch
from continuity_fixture import AsyncCase
from test_multi_reflections import settings,two
from pisces_h01 import soma,probes
from pisces_h01.continuity.journal import Journal,replay,parents
from pisces_h01.continuity.dynamics_soma import latest_disk, observed
from pisces_h01.continuity.cognition_motivation import Proposal

class SomaBridge(AsyncCase):
    def test_legacy_sample_remains_replayable_and_is_replaced_on_maintenance(self):
        async def run(journal, _thread, _gate, _provider):
            owner = journal.boot, journal.epoch, journal.grant
            with self.open() as runtime:
                readings = soma.read(runtime)
                readings["sample_owner"] = dict(value=list(owner), sensor="continuity.owner")
                previous = runtime.record("soma.sampled", "observer",
                                          dict(readings=readings, pressure="unknown", simulated=False))
                self.assertEqual(soma.latest(runtime.db)["id"], previous)
                self.assertIsNone(observed(runtime, owner=owner))
                current = soma.sample(runtime, owner=owner)
                self.assertNotEqual(current, previous)
                self.assertEqual(observed(runtime, owner=owner)["id"], current)
                self.assertEqual(soma.by_ref(runtime.db, previous)["readings"], readings)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(run)

    def test_signed_disk_current_unknown_and_stale(self):
        async def run(j,t,g,p):
            two(j,t); floor=j.control.cfg["disk_floor_bytes"]
            with self.open() as r:
                real=soma.sample(r,force=True)
            sid,risk=latest_disk(j)
            self.assertEqual(sid,real)
            self.assertIsNotNone(risk) # real statvfs read in isolated fixture
            original=probes.resource
            def sample(value,simulated=None):
                def sensor(c,k):
                    if k=="free_bytes":return dict(sensor="statvfs",value=value) if value is not None else dict(error="unknown")
                    return original(c,k)
                with patch.object(probes,"resource",side_effect=sensor):
                    with self.open() as r:return soma.sample(r,force=True,simulated=simulated)
            def option():
                n=next(x for x in g.dynamics.read().nodes if x.id==t)
                return Proposal("wander","synthetic",t,"fixture",n.refs)
            ref=sample(8*floor);s=g.dynamics.tick();op=option()
            self.assertEqual((s.resource_ref,s.disk_risk,s.budget_risk),(ref,0.,0.))
            baseline=g.dynamics.score(op)
            ref=sample(floor);s=g.dynamics.tick()
            self.assertEqual(s.disk_risk,.75)
            self.assertLess(g.dynamics.score(op),baseline)
            row=j.get("cursor",g.dynamics.id)
            self.assertIn(ref,parents(j.events[row.ref],j.detail(row.ref)))
            # Stale high disk reading cannot affect a later score before the tick.
            sample(None)
            self.assertEqual(g.dynamics.score(op),baseline)
            s=g.dynamics.tick();self.assertIsNone(s.disk_risk);self.assertEqual(s.risk,0.)
            sample(0,simulated={"free_bytes":0})
            self.assertEqual(latest_disk(j),(None,None))
            s=g.dynamics.tick();self.assertIsNone(s.disk_risk)
            sample(floor);g.dynamics.tick()
            self.clock.advance(2*j.control.cfg["sample_interval_seconds"]*1000+1)
            self.assertEqual(latest_disk(j),(None,None))
            self.assertEqual(g.dynamics.score(op),baseline)
            self.assertFalse(p.calls)
            self.assertEqual(g.ledger.remaining(),g.grant.calls)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        cfg=settings();cfg.update(journal=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000),
                   clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000),duration=600000)
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)
