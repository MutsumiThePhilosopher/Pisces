"""Actual native H01 adjudications feed only comparable cited H02 samples."""
from dataclasses import replace
from continuity_fixture import AsyncCase
from test_multi_reflections import settings
from test_prediction import event, forecast, result
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.threads import Threads

class PredictionBridge(AsyncCase):
    def test_current_native_covered_outcomes_not_unknown(self):
        # Actual H01 immutable precommitment -> observed outcome. No model.
        ids=[]
        with self.open() as r:
            for p in (.05,.1,.2,.4,.7,.9):
                pid=forecast(r,event("experiment",value="yes"),p,horizon=1000)
                self.clock.advance(10)
                r.signal("result","experiment","yes")
                self.assertEqual(result(r,pid)["actual"],"yes")
                ids.append(pid)
                self.clock.advance(1001)
            gap=forecast(r,event("experiment",value="yes"),.99,horizon=20)
            self.clock.advance(21);r.tick()
            self.assertEqual(result(r,gap)["status"],"expired_unobserved")
            self.assertIsNone(result(r,gap)["brier"])
        async def run(j,t,g,p):
            ts=Threads(j)
            self.assertIsNotNone(g.dynamics.tick())
            self.assertEqual(sum(n.samples for n in g.dynamics.read().nodes),0)
            ts.revise(t,ts.get(t)[0].version,dict(note="cited forecast series",evidence=ids+[gap]))
            s=g.dynamics.tick(); n=next(n for n in s.nodes if n.id==t)
            self.assertEqual(n.samples,6)
            self.assertGreater(n.progress,.1)
            self.assertEqual(len(n.prediction_refs),12)
            self.assertNotIn(gap,n.prediction_refs)
            self.assertEqual(n,g.dynamics.read().nodes[0])
            self.assertFalse(p.calls)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        cfg=settings()
        cfg.update(journal=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000),
                   clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000),duration=600000)
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)

    def test_late_coverage_revision_removes_previously_known_sample(self):
        from uuid import uuid4
        token=str(uuid4())
        start=self.clock()
        with self.open() as r:
            pid=forecast(r,event("revision",value="yes",instance=token),.1,horizon=100)
            self.clock.advance(101)
            ref=self.native.append("observation",source="collector",content="coverage")
            r.coverage("result","revision",start+1,start+100,[ref])
            self.assertEqual(result(r,pid)["reason"],"confirmed_absence")
        async def run(j,t,g,p):
            ts=Threads(j)
            ts.revise(t,1,dict(note="explicit cited native prediction",evidence=[pid]))
            s=g.dynamics.tick()
            self.assertEqual(s.nodes[0].samples,1)
            old=s.nodes[0].prediction_refs
            self.assertEqual(len(old),2)
            # An event that was actually before precommitment invalidates it.
            self.clock.advance(34000)
            with self.open() as r:
                r.signal("result","revision","other",occurred_at=start-1,instance=token)
                self.assertIsNone(result(r,pid)["brier"])
                self.assertEqual(result(r,pid)["status"],"invalid")
            from pisces_h01.continuity.cognition_motivation import Proposal
            old_proposal=Proposal("wander","synthetic",t,"probe",s.nodes[0].refs)
            self.assertIsNone(g.dynamics.score(old_proposal))
            s=g.dynamics.tick()
            self.assertEqual(s.nodes[0].samples,0)
            self.assertEqual(s.nodes[0].prediction_refs,())
            self.assertIsNone(s.nodes[0].progress)
            self.assertFalse(p.calls)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        cfg=settings()
        cfg.update(journal=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000),
                   clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000),duration=600000)
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)
