"""H02 receives evidence through existing signed synthetic Gateway only."""
from dataclasses import replace
from unittest.mock import patch
from test_grounded_motivation_research import EvidenceMotivation
from test_multi_reflections import two
from continuity_fixture import invoke
from pisces_h01.codec import canonical,key
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.journal import replay

class H02Owner(EvidenceMotivation):
    def test_h02_owner_runtime(self):
        async def run(j,t,g,p):
            ts=Threads(j); board=g.compiler.workspace
            a,b,other=two(j,t)
            def digest(tid,n): return canonical(dict(target=key("image-idle-wander",tid),value_digest=n*64))
            first=await self.observe(j,g,t,"synthetic.h02-check","before.a",digest(t,"0"))
            second=await self.observe(j,g,other,"synthetic.h02-check","before.b",digest(other,"0"))
            before=g.ledger.remaining()
            s=g.dynamics.tick()
            self.assertIsNotNone(s)
            self.assertEqual(g.ledger.remaining(),before)
            self.assertEqual(len(p.calls),0)
            self.assertEqual(s,g.dynamics.read())
            self.assertEqual(len(s.nodes),4)
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                winner=g.image_cognition.idle()
                self.assertIn(winner,(t,other))
                loser=other if winner==t else t
                prior=first if winner==t else second
                sid,acquired=self.open_service(j,winner)
                self.assertTrue((await g.submit(invoke(winner,preferred_backend="codex"))).usable)
                from test_workspace import continuity
                packet,wire=p.calls[-1]
                view=continuity(wire)["h02_state"]
                self.assertEqual(view["thread"],winner)
                self.assertEqual(view["scope"],"historical_estimate_not_permission")
                self.assertEqual(len([part for part in packet.manifest["included"] if part["kind"]=="h02_state"]),1)
                row,_,_=g.image_cognition._idle_state()
                after=await self.observe(j,g,winner,"synthetic.h02-check","after.first",digest(winner,"0"),(row.ref,prior,acquired))
                g.image_cognition.settle_idle(winner,self.close(j,winner,sid),interrupted=False,modified=False,completed=True,check_refs=(prior,after))
                ts.transition(winner,ts.get(winner)[0].version,"dormant","quiet")
                self.clock.advance(122000)
                s=g.dynamics.tick()
                self.assertGreater(next(n.saturation for n in s.nodes if n.id==winner),0.)
                self.assertEqual(next(n.saturation for n in s.nodes if n.id==loser),0.)
                before_calls=len(p.calls); await board.update()
                self.assertEqual(before_calls,len(p.calls))
                self.assertEqual(g.image_cognition.idle(),loser)
                sid,_=self.open_service(j,loser)
                self.assertTrue((await g.submit(invoke(loser,preferred_backend="deepseek"))).usable)
                packet2,wire2=g.providers["deepseek"].calls[-1]
                self.assertEqual(continuity(wire2)["h02_state"]["thread"],loser)
                self.assertEqual(continuity(wire2)["h02_state"]["source"],
                                 next(x["refs"][0] for x in packet2.manifest["included"] if x["kind"]=="h02_state"))
                g.image_cognition.settle_idle(loser,self.close(j,loser,sid),interrupted=False,
                                    modified=True,completed=True) # UNKNOWN despite claimed change
                ts.transition(loser,ts.get(loser)[0].version,"dormant","quiet")
                prev=g.dynamics.read()
                s=g.dynamics.tick()
                self.assertEqual(s.watermark,prev.watermark)
                self.assertEqual(next(n.feedback_refs for n in s.nodes if n.id==loser),())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        cfg=self.options()
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)

    def test_h02_stale_feedback_never_reaches_next_board(self):
        async def run(j,t,g,p):
            ts=Threads(j); board=g.compiler.workspace
            _,_,other=two(j,t)
            def digest(tid,n): return canonical(dict(target=key("image-idle-wander",tid),value_digest=n*64))
            first=await self.observe(j,g,t,"synthetic.h02-check","before.a",digest(t,"0"))
            second=await self.observe(j,g,other,"synthetic.h02-check","before.b",digest(other,"0"))
            g.dynamics.tick()
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                winner=g.image_cognition.idle()
                before=first if winner==t else second
                sid,acquired=self.open_service(j,winner)
                self.assertTrue((await g.submit(invoke(winner,preferred_backend="codex"))).usable)
                row,_,_=g.image_cognition._idle_state()
                after=await self.observe(j,g,winner,"synthetic.h02-check","after.stale",
                                         digest(winner,"0"),(row.ref,before,acquired))
                g.image_cognition.settle_idle(winner,self.close(j,winner,sid),interrupted=False,
                                    modified=False,completed=True,check_refs=(before,after))
                ts.transition(winner,ts.get(winner)[0].version,"dormant","quiet")
                self.clock.advance(122000)
                g.dynamics.tick()
                old=next(x[-1] for x in g.image_cognition.idle_candidates() if x[-1].thread==winner)
                self.assertIsNotNone(g.dynamics.score(old))
                self.assertGreater(next(n.saturation for n in g.dynamics.read().nodes if n.id==winner),0.)
                # New revision arrives strictly between tick and election.
                await self.observe(j,g,winner,"synthetic.h02-check","after.stale",
                                   digest(winner,"1"),(row.ref,before,acquired),revision=2,phase="edited")
                self.assertIsNone(g.dynamics.score(old))
                await board.update()
                vals=j.detail(j.get("cursor","board").ref)["facts"]["ranked"]
                self.assertNotIn(ts.get(winner)[1].ref,
                      [x["source"] for x in vals if x["kind"]=="common_reflection"])
                self.assertEqual(len(p.calls),1)
                s=g.dynamics.tick()
                node=next(n for n in s.nodes if n.id==winner)
                self.assertEqual(node.saturation,0.)
                self.assertEqual(node.feedback_refs,())
                # Once stale learned state has been reset, current ordinary
                # grounded candidate can compete again.
                self.assertIsNotNone(g.dynamics.score(old))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        cfg=self.options()
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)

    def test_h02_authorized_restart_no_downtime_and_hard_local_gate(self):
        import asyncio
        from pisces_h01.codec import Rejected
        from pisces_h01.continuity.journal import Journal
        async def run():
            cfg=self.options()
            cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True,h02_local_only=True)
            async with self.env(**cfg) as (j,t,g,p):
                two(j,t)
                s=g.dynamics.tick()
                self.clock.advance(61000)
                s=g.dynamics.tick()
                self.assertEqual(s.elapsed,61.)
                self.assertEqual(len(p.calls),0)
                with self.assertRaisesRegex(Rejected,"h02_local_only"):
                    await g.submit(invoke(t))
                with self.assertRaisesRegex(Rejected,"h02_local_only"):
                    g.ledger.capacity("codex")
                self.assertIsNone(g.image_cognition.idle())
                row=j.get("cursor",g.dynamics.id)
                g.controls.stop("pause")
                self.clock.advance(61000)
                self.assertIsNone(g.dynamics.tick())
                self.assertEqual(row.ref,j.get("cursor",g.dynamics.id).ref)
                first=s
                epoch=j.epoch
            # New explicitly signed synthetic lease, no elapsed downtime credit.
            self.clock.advance(61000)
            cfg["journal"]=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)
            async with self.env(**cfg) as (j,t,g,p):
                self.assertGreater(j.epoch,epoch)
                self.assertEqual(g.dynamics.read(),first)
                after=g.dynamics.tick()
                self.assertEqual(after.elapsed,first.elapsed)
                self.assertEqual({n.id:n for n in after.nodes if n.id in {x.id for x in first.nodes}},
                                 {n.id:n for n in first.nodes})
                fact=j.detail(j.get("cursor",g.dynamics.id).ref)["facts"]
                self.assertTrue(fact["gap"])
                self.assertEqual(fact["elapsed"],0.)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        asyncio.run(asyncio.wait_for(run(),timeout=90))

    def test_h02_resource_activity_unknown_forgoes_recovery(self):
        async def run(j,t,g,p):
            two(j,t);board=g.compiler.workspace
            a=g.dynamics.tick("occupied")
            self.assertEqual(a.load,1.)
            self.clock.advance(120000)
            s=g.dynamics.tick("occupied")
            self.assertGreater(s.load,.8)
            self.assertEqual(g.image_cognition.idle_candidates(),())
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                self.assertFalse(any(x["kind"]=="common_reflection" for x in
                        j.detail(j.get("cursor","board").ref)["facts"]["ranked"]))
                self.clock.advance(120000)
                unknown=g.dynamics.tick("unknown")
                self.assertIsNone(unknown.occupancy)
                self.clock.advance(120000)
                still=g.dynamics.tick("unknown")
                self.assertAlmostEqual(still.load,unknown.load)
                self.assertEqual(still.risk,unknown.risk)
                idle=g.dynamics.tick("idle")
                self.assertEqual(idle.load,still.load)
                self.clock.advance(120000)
                recovered=g.dynamics.tick("idle")
                self.assertLess(recovered.load,.8)
                self.assertTrue(g.image_cognition.idle_candidates())
                await board.update()
                self.assertTrue(any(x["kind"]=="common_reflection" for x in
                        j.detail(j.get("cursor","board").ref)["facts"]["ranked"]))
                self.assertFalse(p.calls)
                self.assertEqual(g.ledger.remaining(),g.grant.calls)
        cfg=self.options();cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)

    def test_h02_unknown_receipt_and_expiry_stop_ticks(self):
        from pisces_h01.continuity.ledger import unknown
        from pisces_h01.codec import Rejected
        async def lose(packet,a,q):return unknown(packet,"lost_stream")
        async def run(j,t,g,p):
            s=g.dynamics.tick();mark=j.get("cursor",g.dynamics.id).ref
            # Actual gateway presented receipt becomes unknown, not false failure.
            outcome=await g.submit(invoke(t))
            self.assertFalse(outcome.usable)
            self.assertEqual(len(p.calls),1)
            self.clock.advance(1000)
            self.assertIsNone(g.dynamics.tick())
            self.assertEqual(j.get("cursor",g.dynamics.id).ref,mark)
            with self.assertRaisesRegex(Rejected,"reconciliation_required"):
                await g.submit(invoke(t))
            self.assertEqual(len(p.calls),1)
            self.clock.advance(600000)
            self.assertIsNone(g.dynamics.tick())
            self.assertEqual(j.get("cursor",g.dynamics.id).ref,mark)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        cfg=self.options();cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,respond=lose,**cfg)
