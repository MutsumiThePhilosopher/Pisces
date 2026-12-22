"""Scoped equal-domain synthetic paired intention cross review, no native dispatcher."""
from unittest.mock import patch
from continuity_fixture import AsyncCase,Provider,invoke
import test_managed_direct as direct_fixture
from pisces_h01.codec import Rejected,canonical
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads,image_impression_sources
from test_workspace import continuity


class PairedIntentionCross(AsyncCase):
    setUp=direct_fixture.Direct.setUp
    post=direct_fixture.Direct.post

    def test_current_paired_author_query_recall_per_reader_and_non_citable(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            source=ts.open("Saved work",delta={"goal":"Investigate gambrel tide",
                "next_action":"Compare gambrel measurements","questions":["What changed in gambrel tide?"]})
            ts.transition(source,1,"dormant","saved plan")
            st,sw=ts.get(source)
            archive=ts.open("Old",delta={"goal":"gambrel old","next_action":"gambrel stale"})
            ts.transition(archive,1,"archived","finished")
            ts.open("Private donor",delta={"next_action":"gambrel private sentinel"},domains=("private",))
            a,b=ts.open(),ts.open()
            other=ts.open("gambrel independent reading")
            ot,ow=ts.get(other)
            dm=Paired(Host(g,self.native),self.store,self.start,route=lambda _:((a,b),()))
            ticket=self.post("What did the gambrel tide need next?")
            self.assertEqual(await dm.poll(),ticket)
            reply=j.get("reply",ticket,required=True)
            obs=j.get("inbox",reply.data["source"],required=True)
            self.assertEqual(reply.data["author"],a)
            calls=[]
            def encoder(texts):
                calls.extend(texts)
                return [(1.,0.) if "gambrel" in x else (0.,1.) for x in texts]
            g.image_cognition.memory_encoder=encoder
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=([],"normal",3,8000,[],0)):
                out=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1];data=continuity(wire)
                self.assertEqual(pkt.manifest["first_reply"],dict(ticket=ticket,source=reply.data["source"]))
                hit,=[x for x in data["image_workspace"] if x["kind"]=="recall" and x["body"]["seed"]["ref"]==sw.ref]
                self.assertEqual(hit["body"]["seed"]["kind"],"intention")
                self.assertEqual(hit["body"]["seed"]["thread_ref"],st.ref)
                self.assertIn("next_action: Compare gambrel measurements",hit["body"]["seed"]["excerpt"])
                part,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(part["recall_intentions"],{sw.ref:st.ref})
                self.assertNotIn(sw.ref,part["recalls"])
                self.assertNotIn(sw.ref,image_impression_sources(j,j.get("unit",out.id).data))
                self.assertNotIn("image_recall_citations",data)
                self.assertFalse(any("private sentinel" in x or "gambrel stale" in x for x in calls))
                self.assertNotIn("private sentinel",canonical(wire))
                unit=j.get("unit",out.id).data
                self.assertEqual(dm.outbound.proposed_reply(unit,reply.data["version"])["id"],ticket)
                with self.assertRaisesRegex(Rejected,"impression_unseen"):
                    ts.revise(a,ts.get(a)[0].version,{"impression":dict(cue="gambrel",statement="A factual claim",
                        assessment="tentative",supports=[sw.ref],challenges=[])},unit=out.id)
                self.assertNotIn("impression",ts.get(a)[1].data["material"])
                cursor=j.get("cursor","board")
                origin,=[x for x in part["native_cards"] if x["ref"]==hit["refs"][0]]
                pin=cursor.data["publications"][origin["id"]]
                self.assertEqual(pin[a],origin["ref"])
                self.assertIn(other,pin)
                self.assertNotIn(b,pin)
                cert=j.detail(pin[a]); other_cert=j.detail(pin[other])
                self.assertNotIn(other,canonical(cert))
                self.assertNotIn(ot.ref,canonical(cert))
                self.assertNotIn(ow.ref,canonical(cert))
                self.assertNotIn(ticket,canonical(other_cert))
                self.assertNotIn(reply.ref,canonical(other_cert))
                self.assertNotIn(obs.ref,canonical(other_cert))
                self.assertNotIn(cursor.ref,canonical(pkt.manifest))
                self.assertTrue(g.valid(pkt.envelope))
                from copy import deepcopy
                from pisces_h01.continuity.common_workspace import live
                forged=deepcopy(part)
                for candidate in forged["native_cards"]:
                    if candidate["id"]==origin["id"]:
                        candidate["ref"]=pin[other]
                forged["refs"]=[pin[other] if r==origin["ref"] else r for r in forged["refs"]]
                self.assertFalse(live(board,pkt.envelope,forged))
                c=await g.submit(invoke(other,preferred_backend="deepseek"))
                self.assertTrue(c.usable)
                cp,cw=g.providers["deepseek"].calls[-1]
                other_hit,=[x for x in continuity(cw)["image_workspace"] if x["kind"]=="recall" and x["body"]["seed"]["ref"]==sw.ref]
                self.assertEqual(other_hit["refs"][0],pin[other])
                self.assertNotIn("first_reply",cp.manifest)
                self.assertNotIn(pin[a],canonical(cp.manifest))
                self.assertEqual(j.get("cursor","board").ref,cursor.ref)
                d=await g.submit(invoke(b,preferred_backend="codex"))
                self.assertTrue(d.usable)
                dp,dw=p.calls[-1]
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==sw.ref
                                     for x in continuity(dw).get("image_workspace",[])))
                self.assertNotIn("first_reply",dp.manifest)
                self.assertEqual(await dm.assign(b),reply.data["version"])
                self.assertFalse(g.valid(pkt.envelope))
                with self.assertRaises(Rejected):dm.outbound.proposed_reply(unit,reply.data["version"])
                new=await g.submit(invoke(b,preferred_backend="codex"))
                self.assertTrue(new.usable)
                np,nw=p.calls[-1]
                nh,=[x for x in continuity(nw)["image_workspace"] if x["kind"]=="recall" and x["body"]["seed"]["ref"]==sw.ref]
                self.assertEqual(np.manifest["first_reply"]["ticket"],ticket)
                self.assertNotEqual(nh["refs"][0],origin["ref"])
                self.assertTrue(g.valid(np.envelope))
                ts.transition(source,st.version,"archived","finished")
                self.assertFalse(g.valid(np.envelope))
                self.assertFalse(j.items("action") or j.items("part") or g.ledger.pending())
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),roles=("monolith",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),paired_dm=True,
                   scheduling=Scheduling(image_cognition=True,image_recall=True,common_projection=True,shared_mind=True,unified_agency=True),
                   options=dict(workspace=True,common_attention=True))

    def test_independent_responder_cannot_consume_monolith_intention_at_role_stop(self):
        from dataclasses import replace
        from pisces_h01.continuity.workspace import optional,seen
        async def run(j,_,g,p):
            ts=Threads(j)
            donor=ts.open("Saved work",delta={"next_action":"Compare rare gambrel reading"})
            ts.transition(donor,1,"dormant","saved")
            dt,dw=ts.get(donor)
            t=ts.open("gambrel inquiry")
            tw=ts.get(t)[1]
            card=optional("coverage_gap",{"reading":"Eligible subject world evidence"},[tw.ref],j.clock(),.9)
            dm=Paired(Host(g,self.native),self.store,self.start,route=lambda _:((t,),()))
            ticket=self.post("What is the next step?");self.assertEqual(await dm.poll(),ticket)
            reply=j.get("reply",ticket,required=True)
            board=g.compiler.workspace
            g.image_cognition.memory_encoder=lambda texts:[(1.,0.) if "gambrel" in x else (0.,1.) for x in texts]
            with self.assertRaisesRegex(Rejected,"common_projection_scope"):
                replace(g.grant,profiles=(g.grant.profiles[0],replace(g.grant.profiles[1],domains=("synthetic","public"))))
            with self.assertRaisesRegex(Rejected,"common_projection_scope|shared_mind_scope"):
                replace(g.grant,paired_dm=False)
            with self.assertRaisesRegex(Rejected,"common_projection_scope"):
                replace(g.grant,purpose="private")
            with patch.object(board,"_collect",return_value=([card],"normal",3,8000,[],0)):
                mono=await g.submit(invoke(t,preferred_backend="codex"));self.assertTrue(mono.usable)
                mp,mw=p.calls[-1]
                typed,=[x for x in continuity(mw)["image_workspace"] if x["kind"]=="recall" and x["body"]["seed"]["ref"]==dw.ref]
                part,=[x for x in mp.manifest["included"] if x["kind"]=="image_workspace"]
                origin,=[x for x in part["native_cards"] if x["ref"]==typed["refs"][0]]
                selection=j.get("cursor","board")
                await g.control("stop","monolith")
                self.assertIsNone(g.controls.status("responder"))
                out=await g.submit(invoke(dm.thread,"responder",sources=(reply.ref,)))
                self.assertTrue(out.usable)
                rp,rw=p.calls[-1];data=continuity(rw)
                self.assertNotIn("image_workspace",data)
                self.assertNotIn(dw.ref,canonical(rp.manifest))
                self.assertNotIn(origin["ref"],canonical(rp.manifest))
                self.assertNotIn("Compare rare gambrel",canonical(rw))
                self.assertIn("Eligible subject world evidence",canonical(rw))
                self.assertEqual(selection.ref,j.get("cursor","board").ref)
                self.assertIsNone(j.get("access",seen(dm.thread,origin["id"])))
                self.assertTrue(g.valid(rp.envelope))
                self.assertFalse(j.items("action") or j.items("part") or g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),roles=("monolith",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),paired_dm=True,
                   scheduling=Scheduling(image_cognition=True,image_recall=True,common_projection=True,shared_mind=True),
                   options=dict(workspace=True,common_attention=True))

    def test_paired_author_reassigned_after_reserve_cannot_release_old_query(self):
        import asyncio
        async def run(j,_,g,p):
            from pisces_h01.continuity import common_workspace as common
            ts=Threads(j)
            donor=ts.open("Saved work",delta={"next_action":"Compare gambrel reading"})
            ts.transition(donor,1,"dormant","saved")
            dr=ts.get(donor)[1].ref
            a,b=ts.open(),ts.open()
            dm=Paired(Host(g,self.native),self.store,self.start,route=lambda _:((a,b),()))
            ticket=self.post("What about gambrel?");self.assertEqual(await dm.poll(),ticket)
            board=g.compiler.workspace
            g.image_cognition.memory_encoder=lambda texts:[(1.,0.) if "gambrel" in x else (0.,1.) for x in texts]
            loop=asyncio.get_running_loop();reserve=g.ledger.reserve;old=[]
            def crossed(packet,*args,**kwargs):
                result=reserve(packet,*args,**kwargs)
                part,=[x for x in packet.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertIn(dr,part["recall_intentions"])
                asyncio.run_coroutine_threadsafe(dm.assign(b),loop).result(timeout=5)
                old.append((packet,part))
                self.assertFalse(common.live(board,packet.envelope,part))
                return result
            left=g.ledger.remaining()
            with patch.object(board,"_collect",return_value=([],"normal",3,8000,[],0)):
                with patch.object(g.ledger,"reserve",side_effect=crossed):
                    out=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertFalse(out.usable);self.assertEqual(out.state,"rejected")
                self.assertEqual(len(old),1)
                self.assertFalse(p.calls or g.providers["deepseek"].calls)
                self.assertFalse(j.get("unit",out.id).data.get("presented"))
                self.assertEqual(g.ledger.remaining(),left-1)
                new=await g.submit(invoke(b,preferred_backend="codex"))
                self.assertTrue(new.usable)
                np,nw=p.calls[-1]
                self.assertEqual(np.manifest["first_reply"]["ticket"],ticket)
                self.assertTrue(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==dr for x in continuity(nw)["image_workspace"]))
                self.assertFalse(j.items("action") or j.items("part") or g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),roles=("monolith",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),paired_dm=True,
                   scheduling=Scheduling(image_cognition=True,image_recall=True,common_projection=True,shared_mind=True,unified_agency=True),
                   options=dict(workspace=True,common_attention=True))

    def test_actual_paired_edit_and_delete_revoke_old_query_and_certificate(self):
        from test_slack_changes import Revisions
        self.advance=lambda:Revisions.advance(self)
        async def run(j,_,g,p):
            ts=Threads(j)
            donor=ts.open("Saved work",delta={"next_action":"Compare gambrel reading"})
            ts.transition(donor,1,"dormant","saved")
            ref=ts.get(donor)[1].ref
            a=ts.open()
            dm=Paired(Host(g,self.native),self.store,self.start,route=lambda _:((a,),()))
            token=self.post("What about gambrel?");self.assertEqual(await dm.poll(),token)
            msg=self.web.items[-1]
            g.image_cognition.memory_encoder=lambda texts:[(1.,0.) if "gambrel" in x else (0.,1.) for x in texts]
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=([],"normal",3,8000,[],0)):
                out=await g.submit(invoke(a,preferred_backend="codex"));self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]
                self.assertTrue(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==ref for x in continuity(wire)["image_workspace"]))
                from pisces_h01.continuity.providers.deep_history import world_bindings,world_live
                retained=world_bindings(pkt.manifest)
                self.assertTrue(retained)
                self.assertTrue(world_live(g,retained,pkt.envelope))
                Revisions.edit(self,msg,"Different phoneme")
                await dm.poll()
                self.assertFalse(world_live(g,retained,pkt.envelope))
                edited,=dm.ready()
                self.assertEqual(j.get("reply",token).data["reason"],"edited")
                self.assertFalse(g.valid(pkt.envelope))
                again=await g.submit(invoke(a,preferred_backend="codex"));self.assertTrue(again.usable)
                ep,ew=p.calls[-1]
                self.assertEqual(ep.manifest["first_reply"]["ticket"],edited["id"])
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==ref for x in continuity(ew).get("image_workspace",[])))
                self.web.items.pop()
                self.web.items.append(dict(type="message",subtype="message_deleted",hidden=True,
                    deleted_ts=msg["ts"],ts=self.advance(),previous_message=msg))
                await dm.poll()
                self.assertFalse(dm.ready())
                self.assertFalse(g.valid(ep.envelope))
                last=await g.submit(invoke(a,preferred_backend="codex"));self.assertTrue(last.usable)
                lp,lw=p.calls[-1]
                self.assertNotIn("first_reply",lp.manifest)
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==ref for x in continuity(lw).get("image_workspace",[])))
                self.assertFalse(j.items("action") or j.items("part") or g.ledger.pending())
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),roles=("monolith",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),paired_dm=True,
                   scheduling=Scheduling(image_cognition=True,image_recall=True,common_projection=True,shared_mind=True,unified_agency=True),
                   options=dict(workspace=True,common_attention=True))
