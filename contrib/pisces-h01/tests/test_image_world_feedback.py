"""Grounded world feedback reaches H01's next model request."""
import secrets

from continuity_fixture import AsyncCase, invoke
from pisces_h01 import predict
from pisces_h01.codec import canonical, millis
from pisces_h01.continuity.journal import Journal
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_prediction import event, file, forecast, result
from test_world import aid, atom, define, status
from test_workspace import continuity


class WorldFeedback(AsyncCase):
    def setup_run(self):
        self.clock.t = millis()
        return Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)

    def test_concrete_counterevidence_is_presented_after_canonical_belief_revision(self):
        journal=self.setup_run()
        marker="route-"+secrets.token_hex(6)
        path=self.native.work/self.control.cfg["probe_dir"]
        path.mkdir()
        target=path/marker
        target.write_text(canonical({"choice":"east"}))
        with self.open() as r:
            define(r,"preferred_route")
            x={"var":"x"}
            r.rule(dict(id="route.reading",version=1,reason="validated local reading",
                        body=[atom("file.field",marker,"choice",x)],
                        head=atom("preferred_route",x)))
            r.probe(marker,"choice")
            east=atom("preferred_route","east",scope="latest:world")
            west=atom("preferred_route","west",scope="latest:world")
            self.assertEqual(status(r,east),"supported")
            pid=forecast(r,file(marker,"field",field="choice",equals="east"),.99,horizon=60000,
                         belief_refs=[aid(east)])
            self.clock.advance(50)
            target.write_text(canonical({"choice":"west"}))
            obs=r.probe(marker,"choice")
            self.assertEqual((status(r,east),status(r,west)),("unknown","supported"))
            self.assertEqual(result(r,pid)["status"],"contradicted")
            self.assertEqual(result(r,pid)["evidence"],[obs])

        async def run(j,t,g,p):
            tid=Threads(j).open(marker)
            out=await g.submit(invoke(tid))
            self.assertTrue(out.usable)
            req=continuity(p.calls[-1][1])
            errors=[r for r in req.get("image_workspace",[]) if r["kind"]=="prediction_error"]
            self.assertEqual(len(errors),1,req.get("image_workspace"))
            evidence=errors[0]["body"]
            self.assertEqual(evidence["prediction"],pid)
            self.assertIn(obs,canonical(evidence))
            self.assertIn("west",canonical(evidence))
            self.assertFalse(j.items("action"))
        self.drive(run,journal=journal,options=dict(workspace=True),
                   scheduling=Scheduling(background=1,image_cognition=True))

    def test_silence_remains_coverage_gap_not_prediction_error_in_next_request(self):
        journal=self.setup_run()
        marker="event-"+secrets.token_hex(6)
        with self.open() as r:
            pid=forecast(r,event(marker,value="recorded"),.99,horizon=1000)
            self.clock.advance(1001)
            r.tick()
            self.assertEqual(result(r,pid)["status"],"expired_unobserved")
            self.assertIsNone(result(r,pid)["brier"])
            self.assertEqual(predict.report(r.db)["metrics"]["event/v1/binary"]["n"],0)
        async def run(j,t,g,p):
            tid=Threads(j).open(marker)
            out=await g.submit(invoke(tid))
            self.assertTrue(out.usable)
            req=continuity(p.calls[-1][1])
            cards=req.get("image_workspace",[])
            self.assertFalse(any(r["kind"]=="prediction_error" for r in cards))
            self.assertTrue(any(r["kind"]=="coverage_gap" and
                                pid in canonical(r["body"]) for r in cards),cards)
        self.drive(run,journal=journal,options=dict(workspace=True),
                   scheduling=Scheduling(background=2,image_cognition=True))
