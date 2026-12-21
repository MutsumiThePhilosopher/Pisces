"""Actual Cognition.run with signed local-only synthetic lease and no native/provider calls."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from continuity_fixture import invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import change,replay
from pisces_h01.continuity.threads import Threads
from test_grounded_motivation_research import EvidenceMotivation

class LocalOwnerClock(EvidenceMotivation):
    def exercise(self,mode):
        async def run(j,t,g,p):
            Threads(j).transition(t,1,"archived","empty local control")
            if mode=="invalid_derived":
                j.emit("runtime.clock",[change("cursor",g.dynamics.id,None,dict(schema="unsupported"))],
                    facts=dict(synthetic_fault=True))
            with self.assertRaisesRegex(Rejected,"h02_local_only"):
                await g.submit(invoke(t))
            with self.assertRaisesRegex(Rejected,"h02_local_only"):
                g.ledger.capacity("codex")
            async def step(_):
                self.fail("native thinker started in signed local-only mode")
            async def stop():pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            if mode=="scoped":await g.control("stop","monolith")
            waits=[]
            async def wait(seconds):
                waits.append(seconds)
                if mode=="pause" and j.get("cursor",g.dynamics.id):
                    await g.control("pause")
                else:self.clock.advance(max(1,round(seconds*1000)))
                await asyncio.sleep(0)
            owner=Cognition(h,wait=wait)
            report=await asyncio.wait_for(owner.run(),30)
            ticks=[j.detail(k)["facts"] for k in j.order if j.events[k]["kind"]=="runtime.clock"
                   and j.detail(k)["facts"].get("h02_dynamics")]
            print(mode,"phase",report["phase"],"ticks",len(ticks),"waits",len(waits),"calls",len(p.calls),
                "remaining",g.ledger.remaining(),"failures",report["failures"],flush=True)
            self.assertFalse(p.calls or j.items("unit") or g.ledger.pending() or report["started"] or report["ended"])
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            if mode=="scoped":
                self.assertEqual(report["phase"],"monolith_stopped")
                self.assertFalse(ticks or waits)
            elif mode=="pause":
                self.assertEqual(report["phase"],"pause")
                self.assertTrue(ticks)
            else:
                self.assertEqual(report["phase"],"expired")
                self.assertTrue(waits)
                if mode=="invalid_derived":
                    self.assertFalse(ticks)
                    self.assertFalse(report["failures"])
                else:
                    self.assertGreaterEqual(len(ticks),2)
                    self.assertGreater(g.dynamics.read().elapsed,0)
                    self.assertFalse(g.dynamics.read().nodes)
        cfg=self.options()
        cfg["duration"]=4000
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True,h02_local_only=True,
                                  exploration=False,projection_ms=1000)
        self.drive(run,**cfg)
    def test_black_room_continues_to_signed_deadline(self):self.exercise("empty")
    def test_explicit_pause_ends_local_clock(self):self.exercise("pause")
    def test_scoped_monolith_stop_still_ends_local_clock(self):self.exercise("scoped")
    def test_unsupported_derived_schema_does_not_stop_whole_owner(self):self.exercise("invalid_derived")
