"""Review-only characterization: a mixed-cohort signed board is not a per-card export proof."""
from unittest.mock import patch

from continuity_fixture import AsyncCase,Provider,invoke
from pisces_h01.codec import Rejected,canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.workspace import optional
from test_workspace import continuity


class MixedScopeBoundary(AsyncCase):
    def test_aggregate_event_taints_narrow_candidate_and_exposes_other_body(self):
        async def run(j,a,g,p):
            ts=Threads(j)
            b=ts.open("Wider cohort",domains=("public",))
            na,nb=ts.get(a)[1],ts.get(b)[1]
            self.assertEqual(set(na.domains),{"synthetic"})
            self.assertEqual(set(nb.domains),{"synthetic","public"})
            ca=optional("coverage_gap",{"reading":"Narrow current measurement"},[na.ref],j.clock(),.9)
            cb=optional("coverage_gap",{"reading":"Wider sentinel evidence"},[nb.ref],j.clock(),.8)
            collect=([ca,cb],"normal",3,8000,[],0)
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=collect):
                first=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertTrue(first.usable)
                na_card=j.get("workspace",ca["id"])
                nb_card=j.get("workspace",cb["id"])
                selected=j.get("cursor","board")
                self.assertEqual(na_card.ref,nb_card.ref)
                self.assertEqual(na_card.ref,selected.ref)
                self.assertEqual(set(na_card.domains),{"synthetic","public"})
                self.assertIn("Wider sentinel evidence",canonical(j.detail(na_card.ref)))
                self.assertTrue(set(j.events[na.ref]["domains"])<=set(p.profile.domains))
                self.assertFalse(set(j.events[na_card.ref]["domains"])<=set(p.profile.domains))
                self.assertFalse(list(board.visible(a,p.profile,current=True)))
                self.assertFalse(continuity(p.calls[-1][1])["broadcast"])
                self.assertNotIn("Wider sentinel evidence",canonical(p.calls[-1][1]))
                # Root-only downgrade would permit the card while handing a
                # potentially broader signed attachment coordinate to the consumer.
                with self.assertRaisesRegex(Rejected,"export_denied"):
                    p.profile.allows(j.events[na_card.ref]["domains"],"monolith")
                broad=await g.submit(invoke(b,preferred_backend="deepseek"))
                self.assertTrue(broad.usable)
                wire=continuity(g.providers["deepseek"].calls[-1][1])
                self.assertEqual({x["body"]["reading"] for x in wire["image_workspace"] if x["kind"]=="coverage_gap"},{"Narrow current measurement","Wider sentinel evidence"})
                self.assertEqual(j.get("cursor","board").ref,selected.ref)
                self.assertFalse(g.ledger.pending() or j.items("action"))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),max_output=1024)
        self.drive(run,calls=8,receive=1024,extra=(Provider(flash),),scheduling=Scheduling(image_cognition=True,image_recall=False),options=dict(workspace=True))

    def test_scoped_publication_fixture_allows_narrow_and_broad_actual_packets(self):
        """Actual rank and journal/wire; test-only split and pinned visibility, not a runtime option."""
        from copy import deepcopy
        from pisces_h01.codec import hashed
        from pisces_h01.continuity.workspace import impressions,seen
        async def run(j,a,g,p):
            ts=Threads(j)
            b=ts.open("Wider cohort",domains=("public",))
            support=ts.open("Narrow source",delta={"note":"A measured tide."})
            claim=ts.open("Narrow interpretation")
            ref=ts.get(support)[1].ref
            claim_body=dict(cue="tide",statement="Narrow current measurement",assessment="tentative",
                            supports=[ref],challenges=[])
            ts.revise(claim,1,{"impression":claim_body},impression_refs=[ref])
            narrow,=list(impressions(j,live_sources=True))
            narrow["score"]=.9
            wide=optional("coverage_gap",{"reading":"Wider sentinel evidence"},[ts.get(b)[1].ref],j.clock(),.8)
            board=g.compiler.workspace
            collect=([narrow,wide],"normal",3,8000,[],0)
            original=j.emit
            visible=board.visible
            stage=[]
            def publish(kind,changes=(),refs=(),facts=None,**kwargs):
                if kind not in ("workspace.broadcast","workspace.selected") or not any(
                        c["collection"]=="cursor" and c["id"]=="board" for c in changes):
                    return original(kind,changes,refs,facts,**kwargs)
                # Actual Workspace.refresh made exactly one choice. Only the
                # test fixture changes the publication shape, not its ranking.
                changes=list(changes)
                roots=[]
                for c in list(changes):
                    if c["collection"]!="workspace": continue
                    data=c["data"]
                    deps=[x for x in changes if x["collection"]=="dependency" and
                          x["id"] in data["dependencies"]]
                    pub=original("workspace.proposed",[*deps,c],data["content"]["refs"],
                                 dict(scoped_fixture=True,id=c["id"]))
                    roots.append(pub)
                    stage.append(pub)
                    changes.remove(c)
                    for x in deps: changes.remove(x)
                cursor=next(c for c in changes if c["collection"]=="cursor" and c["id"]=="board")
                cursor["data"]=dict(cursor["data"],publication_refs={i:j.get("workspace",i).ref
                                                                     for i in cursor["data"]["selected"]})
                return original(kind,changes,[*refs,*roots],facts,**kwargs)
            def pinned(tid,backend,**kw):
                cursor=j.get("cursor","board")
                pins=cursor.data["publication_refs"] if cursor else {}
                for ident,row in visible(tid,backend,**kw):
                    if pins.get(ident)==row.ref:
                        yield ident,row
            def exact(packet):
                cursor=j.get("cursor","board")
                profile=g.grant.backends[packet.envelope["provider"]]
                for part in packet.manifest["included"]:
                    if part["kind"]!="image_workspace": continue
                    for proof in part["native_cards"]:
                        ident,ref_=proof["id"],proof["ref"]
                        row=j.get("workspace",ident)
                        if (not row or ref_!=row.ref or cursor.data["publication_refs"].get(ident)!=ref_
                                or not board.alive(row,ident) or not set(row.domains)<=set(profile.domains)
                                or not set(row.domains)<=set(part["domains"])):
                            return False
                        item=row.data["content"]
                        if proof["hash"]!=hashed(dict(item["data"],source_refs=item["refs"])):
                            return False
                return True
            with patch.object(j,"emit",side_effect=publish),patch.object(board,"visible",side_effect=pinned),patch.object(board,"_collect",return_value=collect):
                first=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertTrue(first.usable)
                packet,wire=p.calls[-1]
                cursor=j.get("cursor","board")
                n=j.get("workspace",narrow["id"]); w=j.get("workspace",wide["id"])
                self.assertEqual(cursor.data["publication_refs"],{narrow["id"]:n.ref,wide["id"]:w.ref})
                self.assertEqual(len(stage),2)
                self.assertNotEqual(n.ref,w.ref)
                self.assertNotIn("Wider sentinel evidence",canonical(j.detail(n.ref)))
                self.assertEqual(set(n.domains),{"synthetic"})
                self.assertEqual(set(w.domains),{"synthetic","public"})
                self.assertIn("Narrow current measurement",canonical(wire))
                self.assertNotIn("Wider sentinel evidence",canonical(wire))
                self.assertNotIn(cursor.ref,canonical(packet.manifest))
                self.assertNotIn(w.ref,canonical(packet.manifest))
                self.assertNotIn(wide["id"],canonical(packet.manifest))
                self.assertTrue(exact(packet))
                self.assertEqual(j.get("access",seen(a,narrow["id"])).data["ref"],n.ref)
                self.assertIsNone(j.get("access",seen(a,wide["id"])))
                broad=await g.submit(invoke(b,preferred_backend="deepseek"))
                self.assertTrue(broad.usable)
                bp,bw=g.providers["deepseek"].calls[-1]
                self.assertEqual(j.get("cursor","board").ref,cursor.ref)
                self.assertTrue(exact(bp))
                self.assertIn("Narrow current measurement",canonical(bw))
                self.assertIn("Wider sentinel evidence",canonical(bw))
                self.assertEqual(j.get("access",seen(b,narrow["id"])).data["ref"],n.ref)
                self.assertEqual(j.get("access",seen(b,wide["id"])).data["ref"],w.ref)
                # Exact narrow proof rejects an altered wider identity.
                from dataclasses import replace
                bad=deepcopy(packet.manifest)
                proof=next(x for x in bad["included"] if x["kind"]=="image_workspace")["native_cards"][0]
                proof.update(id=wide["id"],ref=w.ref)
                self.assertFalse(exact(replace(packet,manifest=bad)))
                # Crash after a staged replacement but before board pin change:
                # old selected ID cannot authorize this new signed row.
                from pisces_h01.continuity.journal import change
                changed=dict(n.data,content=dict(n.data["content"],data=dict(n.data["content"]["data"],statement="Uncommitted replacement")))
                staged=original("workspace.proposed",[change("workspace",narrow["id"],n,changed)],
                                n.data["content"]["refs"],dict(scoped_fixture=True))
                self.assertNotEqual(staged,n.ref)
                self.assertEqual(j.get("cursor","board").ref,cursor.ref)
                self.assertFalse(any(i==narrow["id"] for i,_ in pinned(a,p.profile,current=True)))
                self.assertFalse(exact(packet))
                self.assertFalse(exact(bp))
                # Existing legacy Gateway does not consume the fixture's new
                # exact-pin verifier. Record this actual remaining blocker.
                self.assertTrue(g.valid(packet.envelope))
                self.assertTrue(g.valid(bp.envelope))
                # Independent current-source revision invalidates even this
                # staged old claim, and it cannot become accessible later.
                ts.revise(claim,2,{"note":"Revised assessment context"})
                self.assertFalse(board.alive(j.get("workspace",narrow["id"]),narrow["id"]))
                self.assertFalse(g.valid(packet.envelope))
                self.assertFalse(g.valid(bp.envelope))
                self.assertFalse(j.items("action") or g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),max_output=1024)
        self.drive(run,calls=8,receive=1024,extra=(Provider(flash),),scheduling=Scheduling(image_cognition=True,image_recall=False),options=dict(workspace=True))

    def test_signed_immutable_common_publications_actual_gateway(self):
        from copy import deepcopy
        from pisces_h01.continuity import common_workspace as common
        from pisces_h01.continuity.workspace import impressions,seen
        async def run(j,a,g,p):
            ts=Threads(j)
            b=ts.open("Wider cohort",domains=("public",))
            src=ts.open("Gauge source",delta={"note":"A signed narrow reading."})
            t=ts.open("Interpretation")
            ref=ts.get(src)[1].ref
            ts.revise(t,1,{"impression":dict(cue="gauge",statement="Narrow current measurement",
                assessment="tentative",supports=[ref],challenges=[])},impression_refs=[ref])
            ca,=list(impressions(j,live_sources=True)); ca["score"]=.9
            cb=optional("coverage_gap",{"reading":"Wider sentinel evidence"},[ts.get(b)[1].ref],j.clock(),.8)
            cap=3
            def collect(*_): return [ca,cb],"normal",cap,8000,[],0
            board=g.compiler.workspace
            with patch.object(board,"_collect",side_effect=collect):
                out=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]
                cursor=j.get("cursor","board")
                n=j.get("workspace",ca["id"]);w=j.get("workspace",cb["id"])
                npub,nscope=common.publication(board,ca["id"],n)
                wpub,wscope=common.publication(board,cb["id"],w)
                self.assertEqual(set(nscope),{"synthetic"})
                self.assertEqual(set(wscope),{"synthetic","public"})
                self.assertEqual(n.ref,w.ref)
                self.assertEqual(n.ref,cursor.ref)
                self.assertFalse(j.detail(npub)["changes"])
                self.assertFalse(j.detail(wpub)["changes"])
                self.assertIn("Narrow current measurement",canonical(wire))
                self.assertNotIn("Wider sentinel evidence",canonical(wire))
                self.assertNotIn(cursor.ref,canonical(pkt.manifest))
                self.assertNotIn(wpub,canonical(pkt.manifest))
                self.assertNotIn(cb["id"],canonical(pkt.manifest))
                part,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertTrue(part["common_projection"])
                self.assertNotIn("common_board",part)
                self.assertEqual(j.get("access",seen(a,ca["id"])).data["ref"],npub)
                self.assertIsNone(j.get("access",seen(a,cb["id"])))
                wide=await g.submit(invoke(b,preferred_backend="deepseek"))
                self.assertTrue(wide.usable)
                bp,bw=g.providers["deepseek"].calls[-1]
                self.assertEqual(j.get("cursor","board").ref,cursor.ref)
                self.assertIn("Narrow current measurement",canonical(bw))
                self.assertIn("Wider sentinel evidence",canonical(bw))
                self.assertEqual(j.get("access",seen(b,ca["id"])).data["ref"],npub)
                self.assertEqual(j.get("access",seen(b,cb["id"])).data["ref"],wpub)
                self.assertTrue(g.valid(pkt.envelope));self.assertTrue(g.valid(bp.envelope))
                from pisces_h01.continuity.providers.deep_history import world_bindings,world_live
                narrow=world_bindings(pkt.manifest)
                broad=world_bindings(bp.manifest)
                self.assertTrue(world_live(g,narrow,pkt.envelope))
                self.assertTrue(world_live(g,broad,bp.envelope))
                self.assertFalse(world_live(g,broad,pkt.envelope))
                self.assertFalse(world_live(g,{ca["id"]:n.ref},pkt.envelope))
                # Crash orphan: same exact signed body and scope, different ref;
                # no row mutation and no pin, actual old proof still authorized.
                orphan=j.emit("workspace.proposed",refs=n.data["content"]["refs"],facts=j.detail(npub)["facts"])
                self.assertNotEqual(orphan,npub)
                self.assertEqual(j.get("cursor","board").ref,cursor.ref)
                self.assertEqual(j.get("workspace",ca["id"]).ref,n.ref)
                self.assertTrue(g.valid(pkt.envelope));self.assertTrue(g.valid(bp.envelope))
                bad=deepcopy(part);bad["native_cards"][0]["ref"]=orphan;bad["refs"]=[orphan]
                self.assertFalse(world_live(g,{ca["id"]:orphan},pkt.envelope))
                self.assertFalse(common.live(board,pkt.envelope,bad))
                forged=deepcopy(part);forged["native_cards"][0].update(id=cb["id"],ref=wpub)
                self.assertFalse(common.live(board,pkt.envelope,forged))
                # Change only committed board selection. Narrow pin stays; broad
                # packet's displaced proof becomes stale immediately.
                cap=1
                await board.update()
                self.assertNotEqual(j.get("cursor","board").ref,cursor.ref)
                self.assertTrue(g.valid(pkt.envelope));self.assertFalse(g.valid(bp.envelope))
                self.assertTrue(world_live(g,narrow,pkt.envelope))
                self.assertFalse(world_live(g,broad,bp.envelope))
                ts.revise(t,2,{"note":"Current source revised."})
                self.assertFalse(g.valid(pkt.envelope))
                self.assertFalse(world_live(g,narrow,pkt.envelope))
                self.assertFalse(j.items("action") or g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),max_output=1024)
        self.drive(run,calls=8,receive=1024,extra=(Provider(flash),),scheduling=Scheduling(image_cognition=True,image_recall=False,common_projection=True),options=dict(workspace=True,common_attention=True))

    def test_committed_pin_loss_after_reserve_stops_before_adapter_release(self):
        async def run(j,a,g,p):
            ts=Threads(j);b=ts.open("Wider cohort",domains=("public",))
            ca=optional("coverage_gap",{"reading":"Narrow reading"},[ts.get(a)[1].ref],j.clock(),.9)
            cb=optional("coverage_gap",{"reading":"Wider reading"},[ts.get(b)[1].ref],j.clock(),.8)
            board=g.compiler.workspace
            cap=3
            def collect(*_): return [ca,cb],"normal",cap,8000,[],0
            original=g.ledger.reserve
            def reserve(*args,**kw):
                nonlocal cap
                value=original(*args,**kw)
                cap=1
                board.refresh()
                return value
            left=g.ledger.remaining()
            with patch.object(board,"_collect",side_effect=collect),patch.object(g.ledger,"reserve",side_effect=reserve):
                out=await g.submit(invoke(b,preferred_backend="deepseek"))
            self.assertEqual(out.state,"rejected")
            self.assertFalse(out.usable)
            self.assertFalse(p.calls or g.providers["deepseek"].calls)
            self.assertFalse(j.get("unit",out.id).data.get("presented"))
            self.assertEqual(g.ledger.remaining(),left-1)
            self.assertFalse(j.items("action") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),max_output=1024)
        self.drive(run,calls=8,receive=1024,extra=(Provider(flash),),scheduling=Scheduling(image_cognition=True,image_recall=False,common_projection=True),options=dict(workspace=True,common_attention=True))

    def test_signed_opt_in_and_role_only_stop_preserve_responder(self):
        from dataclasses import asdict,replace
        import json
        from pisces_h01.continuity.policy import Grant
        async def run(j,a,g,p):
            signed=g.grant
            old=replace(signed,scheduling=replace(signed.scheduling,common_projection=False))
            legacy=asdict(old);legacy["scheduling"].pop("common_projection")
            decoded=Grant.load(json.loads(canonical(legacy)))
            self.assertEqual(decoded,old)
            self.assertEqual(decoded.fingerprint,old.fingerprint)
            self.assertNotEqual(old.fingerprint,signed.fingerprint)
            from pisces_h01.continuity.common_workspace import policy_bound
            marked={"included":[{"common_projection":True}]}
            policy_bound(signed,marked)
            with self.assertRaisesRegex(Rejected,"common_projection_scope"):
                policy_bound(old,marked)
            with self.assertRaisesRegex(Rejected,"common_projection_scope"):
                policy_bound(signed,{"included":[{"common_board":"aggregate"}]})
            self.assertEqual(Grant.load(json.loads(canonical(asdict(signed)))),signed)
            with self.assertRaisesRegex(Rejected,"common_projection_scope"):
                replace(signed,paired_dm=True)
            with self.assertRaisesRegex(Rejected,"common_projection_scope"):
                replace(signed,purpose="private")
            await g.control("stop","monolith")
            self.assertEqual(g.controls.status("monolith"),"role_stopped")
            self.assertIsNone(g.controls.status("responder"))
            result=await g.submit(invoke(a,"responder"))
            self.assertTrue(result.usable)
            packet,wire=p.calls[-1]
            self.assertEqual(packet.envelope["role"],"responder")
            self.assertFalse(any(x.get("common_projection") for x in packet.manifest["included"]))
            self.assertNotIn("image_workspace",continuity(wire))
            self.assertFalse(j.items("action") or g.ledger.pending())
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),max_output=1024)
        self.drive(run,calls=8,receive=1024,extra=(Provider(flash),),scheduling=Scheduling(image_cognition=True,image_recall=False,common_projection=True),options=dict(workspace=True,common_attention=True))
