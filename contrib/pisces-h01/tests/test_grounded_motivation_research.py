"""Local synthetic research tests with signed observation fixtures."""
from unittest.mock import patch
from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical, key
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, change, replay, uuid4
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity import cognition_motivation as motivation
from pisces_h01.continuity.grounded_motivation import observation
from test_multi_reflections import receipt_settings, settings, two


class EvidenceMotivation(AsyncCase):
    configuration = staticmethod(settings)

    async def observe(self,j,g,t,source,segment,content,refs=(),revision=1,phase="final"):
        o=Observation(source,segment,revision,j.clock(),content,"synthetic",phase=phase,
                      coverage="covered",threads=(t,),refs=refs)
        await g.inbox.receive(o)
        return j.get("inbox",o.id).ref

    def open_service(self,j,t):
        ident=uuid4()
        service=dict(owner=j.epoch,thread=t,role="monolith",segment=ident,state="active")
        j.emit("focus.acquired",[change("service",ident,None,service)],[Threads(j).get(t)[1].ref],
                      dict(thread=t,role="monolith"))
        return ident,j.get("service",ident,required=True).ref

    def close(self,j,t,ident=None):
        if ident is None:
            ident,_=self.open_service(j,t)
        row=j.get("service",ident,required=True)
        j.emit("focus.yielded",[change("service",ident,row,dict(row.data,state="closed",code=0,
                 errors=[],reason="local_final"))],[row.ref],dict(thread=t,role="monolith"))
        return j.get("service",ident).ref

    def options(self):
        cfg=self.configuration()
        cfg.update(calls=14,duration=600000,journal=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000),
                   clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000))
        return cfg

    def test_objective_feedback_unknown_and_independent_workspace_ranking(self):
        async def run(j,t,g,p):
            a,b,other=two(j,t)
            ts=Threads(j); board=g.compiler.workspace
            def rid(tid): return key("image-idle-wander",tid)
            def digest(tid,n): return canonical(dict(target=rid(tid),value_digest=n*64))
            # Signed before observations exist before activation, and only
            # their exact after records are supplied to the trusted test hook.
            active=await self.observe(j,g,t,"synthetic.h02-check","before.a",digest(t,"0"))
            second=await self.observe(j,g,other,"synthetic.h02-check","before.b",digest(other,"0"))
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                winner=g.image_cognition.idle()
                self.assertIn(winner,(t,other))
                loser=other if winner==t else t
                before=active if winner==t else second
                sid,acquired=self.open_service(j,winner)
                first=await g.submit(invoke(winner,preferred_backend="codex"))
                self.assertTrue(first.usable)
                row,_,_=g.image_cognition._idle_state()
                after=await self.observe(j,g,winner,"synthetic.h02-check","after.first",digest(winner,"0"),(row.ref,before,acquired))
                service=self.close(j,winner,sid)
                g.image_cognition.settle_idle(winner,service,interrupted=False,modified=False,completed=True,check_refs=(before,after))
                hist=g.image_cognition._idle_state()[2].history[-1]
                self.assertEqual((hist.attempts,hist.useful),(1,0))
                self.assertEqual(tuple(hist.feedback[0]),(before,after,"unchanged"))
                ts.transition(winner,ts.get(winner)[0].version,"dormant","quiet")
                self.clock.advance(61000)
                # Existing fresh observations do not consume slots after expiry.
                self.clock.advance(61000)
                await board.update()
                detail=j.detail(j.get("cursor","board").ref)["facts"]
                scores={x["source"]:x["score"] for x in detail["ranked"] if x["kind"]=="common_reflection"}
                winref=ts.get(winner)[1].ref; loseref=ts.get(loser)[1].ref
                self.assertLess(scores[winref],scores[loseref])
                self.assertEqual(g.image_cognition.idle(),loser)
                sid,acquired=self.open_service(j,loser)
                self.assertTrue((await g.submit(invoke(loser,preferred_backend="codex"))).usable)
                row,_,_=g.image_cognition._idle_state()
                prior=active if loser==t else second
                after2=await self.observe(j,g,loser,"synthetic.h02-check","after.second",digest(loser,"1"),(row.ref,prior,acquired))
                g.image_cognition.settle_idle(loser,self.close(j,loser,sid),interrupted=False,modified=False,completed=True,check_refs=(prior,after2))
                h=g.image_cognition._idle_state()[2].history[-1]
                self.assertEqual((h.attempts,h.useful),(1,1))
                self.assertEqual(tuple(h.feedback[0]),(prior,after2,"useful"))
                ts.transition(loser,ts.get(loser)[0].version,"dormant","quiet")
                self.clock.advance(122000); await board.update()
                self.assertEqual(g.image_cognition.idle(),loser)
                self.assertTrue((await g.submit(invoke(loser,preferred_backend="codex"))).usable)
                # No covered check => UNKNOWN, irrespective of workset changes.
                g.image_cognition.settle_idle(loser,self.close(j,loser),interrupted=False,modified=True,completed=True)
                h=g.image_cognition._idle_state()[2].history[-1]
                self.assertEqual((h.attempts,h.useful),(1,1))
                self.assertEqual(len(h.feedback),1)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.options())

    def test_repeated_feedback_saturation_and_neutral_unknown(self):
        p=motivation.Proposal("wander","synthetic","thread","idea",("ref",),cost=1)
        state=motivation.MotivationState()
        baseline=motivation.interest(state,p)
        scores=[]
        for i in range(3):
            state=motivation.settle_verified(state,p,60*i,"unchanged",(f"before{i}",f"after{i}"))
            scores.append(motivation.interest(state,p))
        self.assertGreater(baseline,scores[0])
        self.assertGreater(scores[0],scores[1])
        self.assertGreater(scores[1],scores[2])
        duplicate=motivation.settle_verified(state,p,180,"unchanged",("before2","after2"))
        self.assertEqual(duplicate,state)
        unknown=motivation.settle_verified(state,p,180,"unknown")
        self.assertEqual(unknown.history[0].feedback,state.history[0].feedback)
        self.assertEqual(motivation.interest(unknown,p),scores[-1])
        self.assertEqual(motivation.interest(unknown,p,valid=lambda ref:ref!="after0"),baseline)
        for i in range(3,6):
            state=motivation.settle_verified(state,p,60*i,"useful",(f"before{i}",f"after{i}"))
        self.assertGreater(motivation.interest(state,p),scores[-1])
        self.assertLess(motivation.interest(state,p),baseline)

    async def setup_pair(self,j,t,g):
        ts=Threads(j)
        oa=await self.observe(j,g,t,"instrument.a","one","first independent finding")
        ob=await self.observe(j,g,t,"instrument.b","two","second independent finding")
        a=ts.open("Historical A",delta={"note":"Finding A"},refs=[oa])
        b=ts.open("Historical B",delta={"note":"Finding B"},refs=[ob])
        roots=[ts.get(x)[1].ref for x in (a,b)]
        q="What explains this difference?"
        ts.revise(t,1,{"questions":[q],"impression":dict(cue=q,statement="A comparison is unresolved.",
                  assessment="tentative",supports=roots,challenges=[])},impression_refs=roots)
        for tid in (a,b,t): ts.transition(tid,ts.get(tid)[0].version,"dormant","quiet")
        return oa,ob,roots

    def test_pair_interrupted_resume_once_and_no_duplicate_comparison(self):
        from pisces_h01.continuity.ledger import bound_receipt
        async def run(j,t,g,p):
            await self.setup_pair(j,t,g)
            ts=Threads(j); board=g.compiler.workspace
            initial=g.image_cognition.idle_candidate()[-1]
            self.assertEqual(initial.reason,"explore_grounded_relation")
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                self.assertEqual(g.image_cognition.idle(),t)
                async def interrupted(pkt,activity,wire):
                    return bound_receipt(pkt,"cancelled",activity=uuid4(),usage=None)
                p.respond=interrupted
                self.assertFalse((await g.submit(invoke(t,preferred_backend="codex"))).usable)
                g.image_cognition.settle_idle(t,self.close(j,t),interrupted=True,modified=False,completed=False)
                state=g.image_cognition._idle_state()[2]
                self.assertEqual(len(state.deferred),1)
                self.assertEqual(state.deferred[0].refs,initial.refs)
                self.assertEqual(state.history,())
                await board.update()
                self.assertEqual(g.image_cognition.idle(),t)
                self.assertEqual(g.image_cognition._idle_state()[1]["active"]["kind"],"resume")
                p.respond=None
                self.assertTrue((await g.submit(invoke(t,preferred_backend="codex"))).usable)
                g.image_cognition.settle_idle(t,self.close(j,t),interrupted=False,modified=False,completed=True)
                state=g.image_cognition._idle_state()[2]
                self.assertEqual(state.deferred,())
                self.assertTrue(any(h.id==initial.id and h.tried_pair and h.attempts==0 for h in state.history))
                ts.transition(t,ts.get(t)[0].version,"dormant","quiet")
                self.clock.advance(122000)
                await board.update()
                self.assertIsNone(g.image_cognition.idle())
                self.assertEqual(len(p.calls),2)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.options())

    def test_grounded_pair_exact_current_roots_and_revoke(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            oa,ob,roots=await self.setup_pair(j,t,g)
            candidate=g.image_cognition.idle_candidate()[-1]
            self.assertEqual(candidate.reason,"explore_grounded_relation")
            self.assertEqual(set(candidate.refs),{ts.get(t)[1].ref,*roots,oa,ob})
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                await self.observe(j,g,t,"instrument.a","one","corrected finding",revision=2,phase="edited")
                self.assertIsNone(observation(j,oa,{"synthetic"}))
                # Old elected pair is not allowed to activate as ordinary wander.
                self.assertIsNone(g.image_cognition.idle())
                self.assertFalse(p.calls)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.options())


class ReceiptEvidenceMotivation(EvidenceMotivation):
    """Keep the original single-provider receipt board under the same checks."""
    configuration = staticmethod(receipt_settings)
