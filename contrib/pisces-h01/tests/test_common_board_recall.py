"""Current query-local recall nominates into the existing sole common board."""
from dataclasses import replace
import json
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider, invoke, message
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads, image_impression_sources
from pisces_h01.continuity.workspace import optional, seen
from test_workspace import continuity


class CommonBoardRecall(AsyncCase):
    def test_query_specific_recall_competes_once_and_is_never_broadcast_out_of_scope(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            source=ts.open("Archived crossing",delta={"note":"The ferry berth is closed. West."})
            old=ts.get(source)[1].ref
            ts.transition(source,1,"dormant","Saved evidence")
            private=ts.open("Restricted crossing",delta={"note":"Private sentinel ferry berth closed."},
                            domains=("private",))
            private_ref=ts.get(private)[1].ref
            a=ts.open("何处不能靠船")
            b=ts.open("Unrelated question")
            c=ts.open("何处不能靠船")
            root=ts.get(b)[1].ref
            world=optional("coverage_gap",{"reading":"World evidence"},[root],j.clock(),.9)
            board=g.compiler.workspace
            gathered=([world],"normal",3,12000,[],0)
            calls=[]
            def encoder(texts):
                calls.extend(texts)
                return [(1.,0.,0.) if ("靠船" in x or "ferry berth" in x) else
                        ((0.,1.,0.) if x=="unrelated question" else (0.,0.,1.)) for x in texts]
            g.image_cognition.memory_encoder=encoder
            ia=invoke(a,preferred_backend="codex")
            ib=invoke(b,preferred_backend="deepseek")
            ic=invoke(c,preferred_backend="deepseek")
            peer=g.providers["deepseek"]
            sensors=[replace(message(a,k,"New sensor "+str(k)),threads=(a,b)) for k in (1,2)]
            await g.inbox.ingest(sensors)
            def image(provider):
                pkt,wire=provider.calls[-1]
                part,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                return pkt,part,continuity(wire)["image_workspace"]
            with patch.object(board,"_collect",return_value=gathered):
                first=await g.submit(ia)
                self.assertTrue(first.usable)
                _,first_part,first_cards=image(p)
                initial=j.get("cursor","board")
                self.assertEqual(first_part["common_board"],initial.ref)
                self.assertFalse(any(x["kind"]=="recall" for x in first_cards))
                lost=[x for x in j.detail(initial.ref)["facts"]["ranked"] if x["kind"]=="common_recall"]
                self.assertEqual([x["reason"] for x in lost],["capacity"])
                # A's losing recall is still its current workset/history, not a
                # consumer-local second election. Let one stronger source retire.
                await g.inbox.receive(replace(sensors[0],revision=2,phase="deleted"))
                before=len(p.calls)+len(peer.calls)
                await board.update()
                self.assertEqual(len(p.calls)+len(peer.calls),before)
                current=j.get("cursor","board")
                self.assertNotEqual(initial.ref,current.ref)
                out=await g.submit(ia)
                self.assertTrue(out.usable)
                packet,part,cards=image(p)
                self.assertEqual(part["common_board"],current.ref)
                recall,=[x for x in cards if x["kind"]=="recall"]
                self.assertEqual(recall["body"]["seed"]["ref"],old)
                self.assertEqual(recall["body"]["seed"]["excerpt"],"The ferry berth is closed. West.")
                self.assertEqual(recall["body"]["match"],["dense"])
                self.assertIn(old,image_impression_sources(j,j.get("unit",out.id).data))
                self.assertIn(old,part["refs"])
                # B reads the same board, but query A does not authorize B's
                # memory. It receives no substitute recall nor a consumption credit.
                b_out=await g.submit(ib)
                self.assertTrue(b_out.usable)
                _,b_part,b_cards=image(peer)
                self.assertEqual(b_part["common_board"],current.ref)
                self.assertFalse(any(x["kind"]=="recall" for x in b_cards))
                self.assertNotIn(old,canonical(b_part))
                nominated,=[x for x in part["native_cards"] if x["ref"]==recall["refs"][0]]
                self.assertTrue(j.get("access",seen(a,nominated["id"])))
                self.assertIsNone(j.get("access",seen(b,nominated["id"])))
                matched=await g.submit(ic)
                self.assertTrue(matched.usable)
                _,c_part,c_cards=image(peer)
                self.assertEqual(c_part["common_board"],current.ref)
                c_recall,=[x for x in c_cards if x["kind"]=="recall"]
                self.assertEqual(c_recall["body"],recall["body"])
                coord,=[x for x in c_part["native_cards"] if x["ref"]==c_recall["refs"][0]]
                self.assertEqual(coord,nominated)
                self.assertTrue(j.get("access",seen(c,nominated["id"])))
                recorded=j.get("workspace",nominated["id"])
                self.assertEqual({x["thread"] for x in recorded.data["content"]["data"]["readers"]},{a,c})
                self.assertNotIn(c,canonical(recall["body"]))
                self.assertNotIn(private_ref,canonical(part))
                self.assertFalse(any("private sentinel" in x for x in calls))
                # Same query and scope, corrected source retires the old proof
                # before another consumer could get that generation.
                ts.revise(source,ts.get(source)[0].version,{"note":"The ferry berth is closed. East."})
                new=ts.get(source)[1].ref
                self.assertFalse(g.valid(packet.envelope))
                again=await g.submit(ia)
                self.assertTrue(again.usable)
                newpacket,newpart,newcards=image(p)
                self.assertNotEqual(newpart["common_board"],current.ref)
                hit,=[x for x in newcards if x["kind"]=="recall"]
                self.assertEqual(hit["body"]["seed"]["ref"],new)
                self.assertIn("East.",hit["body"]["seed"]["excerpt"])
                self.assertNotIn(old,canonical(newpart))
                self.assertIn(new,image_impression_sources(j,j.get("unit",again.id).data))
                self.assertTrue(g.valid(newpacket.envelope))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(j.items("action") or g.ledger.pending())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True,image_recall=True),
                   options=dict(workspace=True,common_attention=True))

    def test_common_recall_reaches_real_offline_stdio_and_http_adapter_wire(self):
        from deep_fixture import HTTP, chat
        from test_app_session import Local
        from test_image_provider_wire import image_view
        from pisces_h01.continuity.providers.codex_session import Codex
        from pisces_h01.continuity.providers.deepseek import DeepSeek
        async def run(j,_,g,p):
            ts=Threads(j)
            old=ts.open("Archive",delta={"note":"Gambrel reservoir low."})
            ref=ts.get(old)[1].ref
            ts.transition(old,1,"dormant","Saved evidence")
            a=ts.open("Gambrel")
            b=ts.open("Gambrel")
            local=Local(self.home)
            local.mode("period")
            g.providers["codex"]=Codex(p.profile,local)
            http=HTTP([chat("Offline interpretation")])
            g.providers["deepseek"]=DeepSeek(g.grant.backends["deepseek"],http)
            collected=([],"normal",3,8000,[],0)
            with patch.object(g.compiler.workspace,"_collect",return_value=collected):
                first=await g.submit(invoke(a,preferred_backend="codex"))
                second=await g.submit(invoke(b,preferred_backend="deepseek"))
            self.assertTrue(first.usable and second.usable)
            terra,=local.calls("turn/start")
            flash,=http.calls
            first_wire=image_view(json.loads(terra["input"][0]["text"]))
            second_wire=image_view(json.loads(flash["messages"][-1]["content"]))
            for wire in (first_wire,second_wire):
                hits=[x for x in wire if x["kind"]=="recall"]
                self.assertEqual(len(hits),1)
                self.assertEqual(hits[0]["body"]["seed"]["ref"],ref)
            self.assertEqual(first_wire,second_wire)
            units=[j.get("unit",x.id).data for x in (first,second)]
            parts=[next(m for m in u["manifest"]["included"] if m["kind"]=="image_workspace") for u in units]
            self.assertEqual(parts[0]["common_board"],parts[1]["common_board"])
            self.assertEqual(parts[0]["native_cards"],parts[1]["native_cards"])
            self.assertTrue(all(u["presented"] and u["accounting"]=="known" for u in units))
            self.assertFalse(p.calls or g.ledger.pending() or j.items("action"))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True,image_recall=True),
                   options=dict(workspace=True,common_attention=True))
