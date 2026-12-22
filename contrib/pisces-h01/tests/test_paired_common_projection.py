"""Local common-board paired proof. Real Paired.poll/Gateway; no native dispatcher/send."""
from unittest.mock import patch

from continuity_fixture import AsyncCase,Provider,invoke
import test_managed_direct as direct_fixture
from pisces_h01.codec import Rejected,canonical
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.workspace import optional,seen
from test_workspace import continuity


class PairedCommonProjection(AsyncCase):
    setUp=direct_fixture.Direct.setUp
    post=direct_fixture.Direct.post

    def exercise(self,unified):
        async def run(j,t,g,p):
            ts=Threads(j)
            ts.revise(t,1,{"note":"Keep the relevant reading.","continuations":["Internal unfinished thought"]})
            w=ts.get(t)[1]
            other=ts.open("Unrelated work",delta={"note":"Unrelated work note"})
            hidden=ts.open("Restricted work",delta={"note":"Private source marker"},domains=("private",))
            common=optional("coverage_gap",{"reading":"Shareable current gauge marker"},[w.ref],j.clock(),.99)
            unrelated=optional("coverage_gap",{"reading":"Unrelated global cognition marker"},[ts.get(other)[1].ref],j.clock(),.98)
            restricted=optional("coverage_gap",{"reading":"Private source marker"},[ts.get(hidden)[1].ref],j.clock(),1)
            collected=([common,unrelated,restricted],"normal",3,10000,[],0)
            board=g.compiler.workspace
            host=Host(g,self.native)  # existing broker/Paired only; no native dispatcher
            dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
            ticket=self.post("What did the gauge show?")
            self.assertEqual(await dm.poll(),ticket)
            reply=j.get("reply",ticket,required=True)
            with patch.object(board,"_collect",return_value=collected):
                out=await g.submit(invoke(t,preferred_backend="codex",body="Consider current work."))
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]; intended=continuity(wire)
                cursor=j.get("cursor","board")
                publication=cursor.data["publications"][common["id"]]
                image,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertTrue(image["common_projection"])
                from pisces_h01.continuity.providers.deep_history import world_bindings,world_live
                roots=world_bindings(pkt.manifest)
                self.assertEqual(roots[common["id"]],publication)
                self.assertTrue(world_live(g,roots,pkt.envelope))
                self.assertFalse(world_live(g,roots))
                self.assertFalse(world_live(g,roots,dict(pkt.envelope,thread=other)))
                self.assertFalse(world_live(g,roots,dict(pkt.envelope,epoch=j.epoch+1)))
                self.assertFalse(world_live(g,{common["id"]:j.get("workspace",common["id"]).ref},pkt.envelope))
                self.assertEqual(j.get("access",seen(t,common["id"])).data["ref"],publication)
                self.assertIn("Shareable current gauge marker",canonical(intended))
                self.assertNotIn("Private source marker",canonical(wire))
                self.assertNotIn(cursor.ref,canonical(pkt.manifest))
                self.assertIn("Unrelated global cognition marker",canonical(intended))
                if unified:
                    self.assertEqual(reply.data["author"],t)
                    self.assertEqual(pkt.manifest["first_reply"],dict(ticket=ticket,source=reply.data["source"]))
                    self.assertEqual(pkt.manifest["communication"]["operation"],"reply")
                    # Existing same-author product authority, not a new claim path.
                    unit=j.get("unit",out.id).data
                    self.assertEqual(dm.outbound.proposed_reply(unit,reply.data["version"])["id"],ticket)
                    proof,=[x for x in pkt.manifest["shared_workspace_proofs"] if x["view"]["card"]==common["id"]]
                    self.assertEqual(proof["view"]["card_ref"],publication)
                    self.assertEqual(proof["carrier"]["ref"],publication)
                    self.assertFalse(any(x["kind"]=="shared_workspace" and x["view"]["card"]==common["id"]
                                         for x in pkt.manifest["included"]))
                    self.assertEqual(canonical(intended).count("Shareable current gauge marker"),1)
                    self.assertEqual(j.get("access",seen(t,common["id"])).version,1)
                    with self.assertRaisesRegex(Rejected,"unified_author"):
                        await dm.respond()
                    with self.assertRaisesRegex(Rejected,"unified_author"):
                        await g.submit(invoke(dm.thread,"responder",sources=(reply.ref,)))
                    wrong=await g.submit(invoke(other,preferred_backend="codex"))
                    self.assertTrue(wrong.usable)
                    wrong_packet,_=p.calls[-1]
                    self.assertNotIn("first_reply",wrong_packet.manifest)
                    with self.assertRaises(Rejected):
                        dm.outbound.proposed_reply(j.get("unit",wrong.id).data,reply.data["version"])
                    # Change actual paired observation; old exact author proof is now unusable.
                    from pisces_h01.continuity.inbox import Observation
                    old=j.get("inbox",reply.data["source"]).data["observation"]
                    await g.inbox.receive(Observation("paired.dm",reply.data["segment"],2,j.clock(),
                        "Correction: a different gauge.","synthetic",phase="edited",effects=(CONVERSATION,),
                        threads=(t,dm.thread),refs=tuple(old["refs"])))
                    self.assertFalse(g.valid(pkt.envelope))
                    with self.assertRaises(Rejected):
                        dm.outbound.proposed_reply(unit,reply.data["version"])
                else:
                    self.assertNotIn("first_reply",pkt.manifest)
                    self.assertNotIn("communication",pkt.manifest)
                    await g.control("stop","monolith")
                    self.assertEqual(g.controls.status("monolith"),"role_stopped")
                    self.assertIsNone(g.controls.status("responder"))
                    # No matching ticket -> no shared view/credit.
                    invalid=await g.submit(invoke(dm.thread,"responder"))
                    self.assertTrue(invalid.usable)
                    bad,_=p.calls[-1]
                    self.assertFalse(any(x["kind"]=="shared_workspace" for x in bad.manifest["included"]))
                    self.assertIsNone(j.get("access",seen(dm.thread,common["id"])))
                    response=await g.submit(invoke(dm.thread,"responder",sources=(reply.ref,),body="Reply to current input."))
                    self.assertTrue(response.usable)
                    rp,rw=p.calls[-1];rendered=continuity(rw)
                    self.assertEqual(j.get("cursor","board").ref,cursor.ref)
                    card,=[x for x in rendered["shared_workspace"] if x["id"]==common["id"]]
                    self.assertEqual(card["ref"],publication)
                    self.assertEqual(card["data"]["reading"],"Shareable current gauge marker")
                    self.assertNotIn("image_workspace",rendered)
                    self.assertNotIn("Unrelated global cognition marker",canonical(rendered))
                    self.assertNotIn("Internal unfinished thought",canonical(rendered))
                    self.assertNotIn("Private source marker",canonical(rendered))
                    self.assertNotIn(cursor.ref,canonical(rp.manifest))
                    self.assertEqual(j.get("access",seen(dm.thread,common["id"])).data["ref"],publication)
                    self.assertIsNone(j.get("access",seen(dm.thread,unrelated["id"])))
                    self.assertTrue(g.valid(rp.envelope))
                    # Source revision invalidates selected shared card even with role stopped.
                    ts.revise(t,2,{"note":"Current gauge corrected."})
                    self.assertFalse(g.valid(rp.envelope))
                    await g.control("drain")
                    with self.assertRaises(Rejected):
                        await g.submit(invoke(dm.thread,"responder",sources=(reply.ref,)))
                self.assertFalse(j.items("action") or j.items("part") or g.ledger.pending())
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),roles=("monolith",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),paired_dm=True,
                   scheduling=Scheduling(image_cognition=True,image_recall=False,common_projection=True,
                                         shared_mind=True,unified_agency=unified),
                   options=dict(workspace=True,common_attention=True))

    def test_independent_responder_uses_same_current_selection_after_role_stop(self):
        self.exercise(False)

    def test_unified_first_reply_exact_author_and_carrier_credit(self):
        self.exercise(True)

    def test_shared_source_change_after_reservation_blocks_actual_responder_release(self):
        async def run(j,t,g,p):
            ts=Threads(j);ts.revise(t,1,{"note":"First measurement."})
            w=ts.get(t)[1]
            item=optional("coverage_gap",{"reading":"Shared old gauge marker"},[w.ref],j.clock(),.9)
            host=Host(g,self.native)
            dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
            ticket=self.post("Any update?");self.assertEqual(await dm.poll(),ticket)
            reply=j.get("reply",ticket,required=True)
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=([item],"normal",3,10000,[],0)):
                self.assertTrue((await g.submit(invoke(t,preferred_backend="codex"))).usable)
                left=g.ledger.remaining();before=len(p.calls);reserve=g.ledger.reserve
                def crossed(*a,**kw):
                    value=reserve(*a,**kw)
                    ts.revise(t,2,{"note":"Measurement corrected."})
                    return value
                with patch.object(g.ledger,"reserve",side_effect=crossed):
                    out=await g.submit(invoke(dm.thread,"responder",sources=(reply.ref,)))
                self.assertFalse(out.usable);self.assertEqual(out.state,"rejected")
                self.assertEqual(len(p.calls),before)
                self.assertEqual(g.ledger.remaining(),left-1)
                self.assertFalse(j.get("unit",out.id).data.get("presented"))
                self.assertIsNone(j.get("access",seen(dm.thread,item["id"])))
                again=await g.submit(invoke(dm.thread,"responder",sources=(reply.ref,)))
                self.assertTrue(again.usable)
                output=continuity(p.calls[-1][1])
                self.assertIn("Measurement corrected.",canonical(output))
                self.assertNotIn("Shared old gauge marker",canonical(output))
                self.assertFalse(j.items("action") or g.ledger.pending())
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic","public"),roles=("monolith",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),paired_dm=True,
                   scheduling=Scheduling(image_cognition=True,image_recall=False,common_projection=True,shared_mind=True),
                   options=dict(workspace=True,common_attention=True))

    def delivery_without_native_authority(self,scoped):
        from pisces_h01.continuity.ledger import bound_receipt
        from pisces_h01.continuity.journal import uuid4
        from pisces_h01.continuity.policy import MIXED
        from pisces_h01.continuity.providers.tariff import companion
        from pisces_h01.continuity.outer_reply_proof import slot
        from sandbox import slack_gate
        async def run(j,t,g,p):
            ts=Threads(j);ts.revise(t,1,{"note":"A reading is ready."})
            item=optional("coverage_gap",{"reading":"Current gauge measurement"},[ts.get(t)[1].ref],j.clock(),.99)
            host=Host(g,self.native)  # existing local proof route; no native shell
            dm=Paired(host,self.store,self.start,route=lambda _:((t,),()),synthetic_unified=True)
            token=self.post("Could I have the reading?")
            self.assertEqual(await dm.poll(),token)
            job=j.get("reply",token).data
            parts=("Here is the eastern reading.","The next gauge still needs checking.")
            code="continuity reply <<'MESSAGE'\n"+"\n[[next]]\n".join(parts)+"\nMESSAGE"
            roles=[]
            async def model(pkt,activity,wire):
                roles.append((pkt.envelope["role"],pkt.envelope["thread"]))
                self.assertEqual(pkt.envelope["provider"],"codex")
                return bound_receipt(pkt,"completed",effective=pkt.envelope["effort"],activity=uuid4(),
                                     response="```bash\n"+code+"\n```",usage=dict(in_tok=121,out_tok=58,think_tok=16))
            p.respond=model
            now=self.time
            def clock():
                nonlocal now
                now+=4
                return now
            self.store.clock=clock
            effects=[];original=slack_gate.Exchange.submit
            def wrap(ex,packet):
                self.assertFalse(ex.real)
                effects.append(packet)
                return original(ex,packet)
            board=g.compiler.workspace
            from pisces_h01.continuity import unified_reply
            causes=[];exchange=unified_reply._exchange
            def inspect(*a,**kw):
                try:
                    return exchange(*a,**kw)
                except Exception as exc:
                    causes.append((type(exc).__name__,str(exc)))
                    raise
            with patch.object(board,"_collect",return_value=([item],"normal",3,10000,[],0)),patch.object(slack_gate.Exchange,"submit",wrap),patch.object(unified_reply,"_exchange",side_effect=inspect):
                self.assertEqual(await dm.respond(),"unknown")
                with self.assertRaises(Rejected):
                    await dm.respond()
            self.assertEqual(roles,[("monolith",t)])
            self.assertEqual(len(p.calls),1)
            self.assertEqual(causes,[("Rejected","pair_scope")])
            self.assertFalse(effects)  # No privileged exchange submission.
            self.assertEqual(j.get("reply",token).data["state"],"unknown")
            outer=j.get("cursor",slot(j,job["segment"])).data
            self.assertEqual(outer["states"],["unknown","reserved"])
            publication=(j.get("cursor","board").data["publications"][item["id"]] if scoped
                         else j.get("workspace",item["id"]).ref)
            credit=j.get("access",seen(t,item["id"]))
            self.assertEqual((credit.data["ref"],credit.version),(publication,1))
            self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
            self.assertFalse(j.items("action") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,calls=12,paired_dm=True,reply_parts=2,policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True,image_recall=False,common_projection=scoped,shared_mind=True),
                   extra=(Provider(companion(4,"synthetic")),),options=dict(workspace=True,common_attention=scoped))

    def test_missing_native_authority_blocks_scoped_synthetic_delivery(self):
        self.delivery_without_native_authority(True)

    def test_missing_native_authority_blocks_legacy_synthetic_delivery(self):
        self.delivery_without_native_authority(False)
