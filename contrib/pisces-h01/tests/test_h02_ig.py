"""Signed estimate probes compete in actual one-board synthetic Gateway.

No probe grants a new action, and no textual result is its own reward.
"""
from dataclasses import replace
from unittest.mock import patch
from continuity_fixture import invoke
from test_grounded_motivation_research import EvidenceMotivation
from test_multi_reflections import settings,two
from pisces_h01.codec import key,canonical
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.cognition_motivation import Hypothesis,Probe,Proposal
from test_workspace import continuity

class H02InformationGain(EvidenceMotivation):
    def opts(self):
        cfg=settings()
        cfg.update(calls=14,journal=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000),
                   clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000),duration=600000)
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        return cfg
    def test_signed_ig_same_board_uninformative_and_revised_deck(self):
        async def run(j,t,g,p):
            a,b,other=two(j,t)
            ts=Threads(j);board=g.compiler.workspace
            refs=[ts.get(a)[1].ref,ts.get(b)[1].ref]
            hs=(Hypothesis("A",.5,(refs[0],)),Hypothesis("B",.5,(refs[1],)))
            good=Probe(key("probe","good"),"synthetic",t,(("A",1.),("B",0.)),1.,tuple(refs))
            bad=Probe(key("probe","independent"),"synthetic",other,(("A",.5),("B",.5)),1.,tuple(refs))
            costly=replace(good,id=key("probe","high_cost"),cost=14.)
            g.dynamics.tick()
            deck=g.image_cognition.register_probes(hs,(good,bad,costly))
            self.assertTrue(deck)
            proposals=g.image_cognition.idle_candidates()
            probe=next(x[-1] for x in proposals if x[-1].kind=="probe")
            ident=probe.id
            self.assertEqual(probe.id,ident);self.assertEqual(probe.information_gain,1.)
            self.assertEqual(len([x for x in proposals if x[-1].thread==t]),2) # wander competes too
            self.assertEqual(sum(x[-1].kind=="probe" for x in proposals),1)
            self.assertFalse(p.calls)
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                detail=j.detail(j.get("cursor","board").ref)["facts"]["ranked"]
                row=next(x for x in detail if x["id"]==key("common-native","common_reflection",t,ident))
                self.assertEqual(row["inputs"]["h02"]["features"]["information_value"],1.)
                self.assertEqual(row["reason"],"selected")
                self.assertGreater(row["score"],next(x["score"] for x in detail if x["id"]==key("common-native","common_reflection",t)))
                self.assertEqual(g.image_cognition.idle(),t)
                # The old proof remains invalid if the deck is replaced
                # before the request, even if a same-ID new estimate appears.
                marker=g.image_cognition._idle_state()[1]["activation"]
                oldrow,old,_=g.image_cognition._idle_state()
                self.assertTrue(g.image_cognition.fresh_plan(oldrow,old["active"],marker,("synthetic",)))
                # Provider packet must use actual selected source, no new action.
                out=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]
                frame=continuity(wire)["image_workspace"]
                card=next(x for x in frame if x["kind"]=="explore")
                self.assertTrue(card["body"]["estimated_only"])
                self.assertEqual(card["body"]["id"],ident)
                self.assertEqual(card["body"]["information_gain"],1.)
                self.assertEqual(pkt.manifest["background_plan"]["sources"],list(probe.refs))
                self.assertFalse(j.items("action"))
                # Same ID, now uninformative signed probe: old active proof expires.
                g.image_cognition.register_probes(hs,(replace(good,likelihoods=(("A",.5),("B",.5))),))
                self.assertFalse(g.image_cognition.fresh_plan(oldrow,old["active"],marker,("synthetic",)))
                self.assertFalse(g.valid(pkt.envelope))
                self.assertEqual(len(p.calls),1)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.opts())

    def test_verified_resolution_same_digest_not_repeated_until_new_source(self):
        async def run(j,t,g,p):
            a,b,other=two(j,t);ts=Threads(j);board=g.compiler.workspace
            refs=[ts.get(a)[1].ref,ts.get(b)[1].ref]
            hs=(Hypothesis("A",.5,(refs[0],)),Hypothesis("B",.5,(refs[1],)))
            good=Probe(key("probe","same_digest"),"synthetic",t,(("A",1.),("B",0.)),1.,tuple(refs))
            deck=g.image_cognition.register_probes(hs,(good,))
            ident=g.image_cognition.h02_probes(*ts.get(t),("synthetic",))[0].id
            before=await self.observe(j,g,t,"synthetic.h02-probe","before.resolution",
                          canonical(dict(target=ident,unknown=True,value_digest="0"*64)))
            g.dynamics.tick()
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                self.assertEqual(g.image_cognition.idle(),t)
                row,v,_=g.image_cognition._idle_state()
                self.assertEqual(v["active"]["id"],ident)
                sid,acquired=self.open_service(j,t)
                self.assertTrue((await g.submit(invoke(t,preferred_backend="codex"))).usable)
                # Same content digest, but the properly covered binary
                # outcome now resolves the prior 50/50 ambiguity.
                after=await self.observe(j,g,t,"synthetic.h02-probe","after.resolution",
                          canonical(dict(target=ident,positive=True,value_digest="0"*64)),
                          (row.ref,before,acquired))
                g.image_cognition.settle_idle(t,self.close(j,t,sid),interrupted=False,modified=False,
                                             completed=True,check_refs=(before,after))
                hist=next(h for h in g.image_cognition._idle_state()[2].history if h.id==ident)
                self.assertEqual((hist.attempts,hist.useful,hist.tried_pair),(1,1,True))
                self.assertEqual(tuple(hist.feedback[0]),(before,after,"useful"))
                fact=j.detail(g.image_cognition._idle_state()[0].ref)["facts"]
                self.assertEqual(fact["feedback_kind"],"verified_probe_information")
                self.assertEqual(fact["semantic_quality"],"unassessed")
                ts.transition(t,ts.get(t)[0].version,"dormant","quiet")
                self.clock.advance(122000)
                s=g.dynamics.tick()
                n=next(x for x in s.nodes if x.id==t)
                self.assertIn(deck,n.feedback_refs)
                self.assertGreater(n.activation,n.base)
                self.assertFalse(any(x[-1].id==ident for x in g.image_cognition.idle_candidates()))
                self.assertEqual(g.image_cognition.register_probes(hs,(good,)),deck)
                # Changed evidence source and a new explicit bounded estimate:
                # genuine revision opens a different candidate, old learned
                # deck-specific evidence becomes ineligible.
                new_source=await self.observe(j,g,t,"synthetic.instrument","observation.new","new covered source")
                revised=replace(good,refs=(*good.refs,new_source),likelihoods=(("A",.9),("B",.1)))
                newdeck=g.image_cognition.register_probes(hs,(revised,))
                self.assertNotEqual(deck,newdeck)
                s=g.dynamics.tick()
                n=next(x for x in s.nodes if x.id==t)
                self.assertNotIn(deck,n.feedback_refs)
                new_id=g.image_cognition.h02_probes(*ts.get(t),("synthetic",))[0].id
                self.assertNotEqual(new_id,ident)
                self.assertTrue(any(x[-1].id==new_id for x in g.image_cognition.idle_candidates()))
                from pisces_h01.continuity.common_workspace import nominations
                c=next(x for x in nominations(board,j.clock()) if x["id"]==key("common-native","common_reflection",t,new_id))
                item=dict(kind=c["kind"],target=c["target"],refs=c["refs"],changed=c["changed"],data=c["_data"])
                self.assertFalse(board._sensitive(item))
                self.assertTrue(board._sensitive(dict(item,data=dict(item["data"],reason="card 1111222233334444"))))
                self.assertTrue(board._sensitive(dict(item,data=dict(item["data"],information_gain=.1234567890123456))))
                await board.update()
                selected=j.get("cursor","board").data["selected"]
                self.assertIn(key("common-native","common_reflection",t,new_id),selected,
                              j.detail(j.get("cursor","board").ref)["facts"]["ranked"])
                self.assertNotIn(key("common-native","common_reflection",t,ident),selected)
                # Reopened competition does not guarantee actual selection:
                # existing fairness debt may favor the other pending thought.
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.opts())

    def test_measured_local_wall_forecast_against_actual_load(self):
        holder={}
        async def respond(packet,activity,q):
            g=holder["g"]
            g.dynamics.tick("occupied")
            self.clock.advance(12000)
            s=g.dynamics.tick("occupied")
            holder["actual"]=s.load
            return "synthetic known terminal"
        async def run(j,t,g,p):
            holder["g"]=g
            g.dynamics.tick()
            self.assertIsNone(g.dynamics.prediction(g.dynamics.read(),Proposal("wander","synthetic",t,"x",g.dynamics.read().nodes[0].refs)))
            self.assertTrue((await g.submit(invoke(t)) ).usable)
            g.dynamics.tick("idle")
            s=g.dynamics.read()
            option=Proposal("wander","synthetic",t,"x",s.nodes[0].refs)
            forecast=g.dynamics.prediction(s,option)
            self.assertEqual(forecast["coverage"],"observed_wall_upper_bound")
            self.assertEqual(forecast["horizon_s"],12.)
            self.assertGreater(forecast["work_load"],forecast["rest_load"])
            self.assertTrue((await g.submit(invoke(t))).usable)
            self.assertAlmostEqual(holder["actual"],forecast["work_load"],places=9)
            self.assertEqual(len(p.calls),2)
        self.drive(run,respond=respond,**self.opts())

    def test_ig_value_actual_board_ablation_and_source_swap(self):
        async def run(j,t,g,p):
            a,b,other=two(j,t);ts=Threads(j);board=g.compiler.workspace
            refs=tuple(ts.get(x)[1].ref for x in (a,b))
            hs=(Hypothesis("A",.5,(refs[0],)),Hypothesis("B",.5,(refs[1],)))
            high=Probe(key("swap","first"),"synthetic",t,(("A",1.),("B",0.)),1.,refs)
            low=Probe(key("swap","second"),"synthetic",other,(("A",.8),("B",.2)),1.,refs)
            g.image_cognition.register_probes(hs,(high,low))
            g.dynamics.tick()
            with patch.object(board,"_collect",return_value=([],"normal",1,8000,[],0)):
                def selected():
                    ids=j.get("cursor","board").data["selected"];self.assertEqual(len(ids),1)
                    return j.get("workspace",ids[0]).data["content"]
                # Same current candidates and trusted source, only IG feature off.
                real=g.dynamics.estimate
                def no_ig(outcome):
                    return real(replace(outcome,information_gain=0.)) if outcome.kind=="probe" else real(outcome)
                with patch.object(g.dynamics,"estimate",side_effect=no_ig):
                    await board.update()
                    self.assertEqual(selected()["data"]["kind"],"wander")
                await board.update()
                self.assertEqual((selected()["target"],selected()["data"]["kind"]),(t,"probe"))
                # Swap the signed likelihood assignment and registration order;
                # high gain follows a different grounded thread, not a fixed ID.
                g.image_cognition.register_probes(hs,(replace(low,likelihoods=high.likelihoods),
                                                       replace(high,likelihoods=low.likelihoods)))
                await board.update()
                self.assertEqual((selected()["target"],selected()["data"]["kind"]),(other,"probe"))
                self.assertFalse(p.calls)
                self.assertEqual(g.image_cognition.idle(),other)
                self.assertTrue((await g.submit(invoke(other))).usable)
                pkt,wire=p.calls[-1]
                self.assertEqual(next(c for c in continuity(wire)["image_workspace"] if c["kind"]=="explore")["body"]["information_gain"],1.)
                self.assertEqual(len(p.calls),1)
        self.drive(run,**self.opts())

    def test_unknown_probe_result_is_not_low_gain_or_one_shot(self):
        async def run(j,t,g,p):
            a,b,_=two(j,t);ts=Threads(j);board=g.compiler.workspace
            refs=tuple(ts.get(x)[1].ref for x in (a,b))
            hs=(Hypothesis("A",.5,(refs[0],)),Hypothesis("B",.5,(refs[1],)))
            raw=Probe(key("probe","unknown"),"synthetic",t,(("A",1.),("B",0.)),1.,refs)
            deck=g.image_cognition.register_probes(hs,(raw,));ident=g.image_cognition.h02_probes(*ts.get(t),("synthetic",))[0].id
            g.dynamics.tick()
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                self.assertEqual(g.image_cognition.idle(),t)
                self.assertTrue((await g.submit(invoke(t))).usable)
                g.image_cognition.settle_idle(t,self.close(j,t),interrupted=False,modified=True,completed=True)
                h=next(h for h in g.image_cognition._idle_state()[2].history if h.id==ident)
                self.assertEqual((h.attempts,h.useful,h.tried_pair),(0,0,False))
                self.assertFalse(h.feedback)
                self.assertEqual(j.detail(g.image_cognition._idle_state()[0].ref)["facts"]["outcome"],"unknown")
        self.drive(run,**self.opts())


    def test_typed_decimal_not_pan_but_author_text_still_blocked(self):
        from pisces_h01.continuity.workspace import sensitive_card
        ref=key("synthetic","source");tid=key("synthetic","thread")
        item=dict(kind="common_reflection",target=tid,changed=0,refs=[ref],
                  data=dict(kind="probe",scope="synthetic",thread=tid,id=key("synthetic","probe"),
                            refs=[ref],information_gain=.5310044064107189,cost=1.,reason="estimated_check"))
        self.assertTrue(sensitive_card(item)) # no current signed compiler proof
        self.assertFalse(sensitive_card(item,verified_probe=True))
        # Synthetic fixture string exercises unchanged prose scanner.
        item["data"]["reason"]="card 1111222233334444"
        self.assertTrue(sensitive_card(item,verified_probe=True))

    def test_probe_numeric_validation_rejects_untyped_and_out_of_range(self):
        from pisces_h01.continuity.workspace import sensitive_card
        from pisces_h01.codec import Rejected
        ref=key("synthetic","source");tid=key("synthetic","thread")
        item=dict(kind="common_reflection",target=tid,changed=0,refs=[ref],
                  data=dict(kind="probe",scope="synthetic",thread=tid,id=key("synthetic","probe"),
                            refs=[ref], information_gain=.5,cost=1.,reason="estimated_check"))
        for field,value in (("information_gain",float("nan")),("information_gain",1.1),
                            ("information_gain","0.5310044064107189"),("cost",181),("cost",-1.)):
            with self.subTest(field=field,value=value), self.assertRaises(Rejected):
                sensitive_card(dict(item,data=dict(item["data"],**{field:value})),verified_probe=True)
