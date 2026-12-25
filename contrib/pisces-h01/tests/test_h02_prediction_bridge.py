"""Actual native H01 adjudications feed only comparable cited H02 samples."""
from dataclasses import replace
from unittest.mock import patch
from continuity_fixture import AsyncCase, invoke
from support import Case
from test_background_recovery import setup
from test_multi_reflections import settings
from test_prediction import event, forecast, result
from test_workspace import continuity
from pisces_h01.continuity.common_workspace import nominations
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.workspace import optional


class PredictionSnapshot(Case):
    def test_sampling_uses_committed_snapshot_while_writer_is_reserved(self):
        from uuid import uuid4

        from pisces_h01.continuity.dynamics import Node, Profile
        from pisces_h01.continuity.dynamics_prediction import read_samples
        from pisces_h01.store import lock

        with self.open() as r:
            pid = forecast(r, event("snapshot", value="yes"), .75)
            self.clock.advance(10)
            r.signal("result", "snapshot", "yes")
            oid = result(r, pid)["id"]

        journal = Journal(self.control, clock=self.clock)
        with journal.owner("sample", str(uuid4()), domain="synthetic"):
            threads = Threads(journal)
            thread = threads.open("Synthetic forecast")
            threads.revise(thread, 1, dict(note="Known receipt", evidence=[pid]))
            work = threads.get(thread)[1]
            node = Node(thread, (work.ref,))
            with lock(self.control):
                sample, = read_samples(journal, (node,), Profile())
            self.assertEqual(sample.samples, 1)
            self.assertEqual(sample.prediction_refs, (pid, oid))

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
            source, _ = setup(j, t)
            self.assertIsNotNone(g.dynamics.tick())
            self.assertEqual(sum(n.samples for n in g.dynamics.read().nodes),0)
            ts.revise(t,ts.get(t)[0].version,dict(note="cited forecast series",evidence=ids+[gap]))
            s=g.dynamics.tick(); n=next(n for n in s.nodes if n.id==t)
            self.assertEqual(n.samples,6)
            self.assertGreater(n.progress,.1)
            self.assertEqual(len(n.prediction_refs),12)
            self.assertNotIn(gap,n.prediction_refs)
            self.assertIn(n,g.dynamics.read().nodes)
            self.assertFalse(p.calls)
            snapshot = j.get("cursor", g.dynamics.id)
            self.assertTrue(set(ids) <= set(j.events[snapshot.ref]["refs"]))

            board = g.compiler.workspace
            full, = [item for item in nominations(board, j.clock())
                     if item["kind"] == "common_reflection"]
            ablated = replace(s, nodes=tuple(replace(node, progress=None) if node.id == t else node
                                             for node in s.nodes))
            with patch.object(g.dynamics, "read", return_value=ablated):
                neutral, = [item for item in nominations(board, j.clock())
                            if item["kind"] == "common_reflection"]
            self.assertEqual(full["id"], neutral["id"])
            self.assertGreater(full["score"] - neutral["score"], .02)
            # Use the native board with exactly one slot and the same competitor
            # in both arms. Its retention bonus is smaller than half the gap.
            competitor = optional("coverage_gap", {"reading": "Unrelated covered sensor"},
                                  [ts.get(source)[1].ref], j.clock(), (full["score"] + neutral["score"]) / 2)
            with patch.object(board, "_collect", return_value=([competitor], "normal", 1, 8000, [], 0)):
                with patch.object(g.dynamics, "read", return_value=ablated):
                    await board.update()
                    self.assertEqual(j.get("cursor", "board").data["selected"], [competitor["id"]])
                    self.assertIsNone(g.image_cognition.idle())
                await board.update()
                self.assertEqual(j.get("cursor", "board").data["selected"], [full["id"]])
                self.assertEqual(g.image_cognition.idle(), t)

            receipt = await g.submit(invoke(t, preferred_backend="codex"))
            self.assertTrue(receipt.usable)
            packet, wire = p.calls[-1]
            view = continuity(wire)["h02_state"]
            part, = [item for item in packet.manifest["included"] if item["kind"] == "h02_state"]
            self.assertEqual(part["refs"], [snapshot.ref])
            self.assertEqual(view["source"], snapshot.ref)
            self.assertEqual(view["current_thread"]["progress"], n.progress)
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
