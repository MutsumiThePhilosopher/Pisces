"""Two-phase session change uses the normal permit. The read-test can never act."""
import asyncio
import json
import secrets

from continuity_fixture import AsyncCase,Provider,invoke,message
from deep_fixture import profile, HTTP, chat
from pisces_h01.codec import canonical, Rejected
from pisces_h01.continuity.migration import Transfer,expected
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.sessions import session_key
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash


def material(q):
    return json.loads(q["messages"][-1]["content"].split("\n",1)[1])["focus"]


def target_view(q):
    data=json.loads(q["messages"][-1]["content"])
    return material({"messages":data["input"]})


class TransferTest(AsyncCase):
    def test_M01_M08_M09_M10_X2_bidirectional_actual_read_and_action(self):
        first,second=[secrets.token_hex(10) for _ in range(2)]
        private=secrets.token_hex(12)
        source=[]
        topic="Two views of a line of poetry"
        async def mock(packet,a,q):
            if packet.manifest["read_test"]:
                self.assertNotIn(private,canonical(q))
                return canonical(expected(material(q)))
            source.append(q["system"])
            if len(source)==1:
                data=canonical(dict(open=[first,second],page="41",discarded=["mistaken source"]))
                return bash("printf '%s' '"+data+"' | continuity keep\nFINAL='unresolved'")
            self.assertNotIn(private,canonical(q))
            w=material(q)
            return bash("printf '%s' '"+w["workset"]["material"]["open"][0]+"' > back\nFINAL='returned'")

        async def test(j,t,g,p):
            received=[]
            def output(calls):
                view=target_view(calls[-1])
                received.append(view)
                if len(calls)==1:
                    return chat(canonical(expected(view)),opaque=private)
                choice=view["workset"]["material"]["open"][1]
                return chat(bash("printf '%s' '"+choice+"' > next\nFINAL='reread'"),opaque=private)
            link=HTTP(output)
            deep=g.providers["deepseek"]=DeepSeek(profile(),link)
            m=Transfer(g)
            k=session_key(t,"monolith")
            async with Host(g,self.native) as host:
                s=await host.step(t)
                self.assertEqual(s.finish,"local_final",s)
                previous=j.get("session",k).data
                # The native system (before the compiler) determines affinity.
                from pisces_h01.continuity.context import SHARED,BOUNDARY
                system=source[0].removeprefix(SHARED+"\n\n"+BOUNDARY+"\n\n")
                request=await m.move(t,"deepseek",system)
                self.assertFalse(g.valid(j.get("unit",request).data))
                self.assertFalse(g.valid(j.get("unit",s.units[0]).data))
                self.assertEqual(received[0]["workset"]["material"]["open"],[first,second])
                row=j.get("session",k).data
                self.assertNotEqual(row["id"],previous["id"])
                self.assertEqual(row["generation"],previous["generation"]+1)
                self.assertEqual(row["provider"],"deepseek")
                follow=await host.step(t)
                self.assertEqual(follow.finish,"local_final",follow)
                self.assertEqual((self.native.work/"next").read_text(),second)
                self.assertEqual(len(link.calls),2)
                self.assertIn(private,canonical(link.calls[1]))
                await m.move(t,"codex",system)
                self.assertFalse(deep.transcripts)
                back=await host.step(t)
                self.assertEqual(back.finish,"local_final",back)
                self.assertEqual((self.native.work/"back").read_text(),first)
                self.assertEqual(len(j.items("action")),3)
                self.assertEqual(len(j.items("unit")),5)
                self.assertEqual(len(j.items("thread")),1)
                from pisces_h01.continuity.diagnostics import describe
                report=describe(j,"migration-report",t)
                for historical in (previous,row):
                    archived=describe(j,"inspect-session",historical["id"])
                    self.assertFalse(archived["latest_binding"] or archived["live_resume_verified"])
                    self.assertEqual(archived["provider"],historical["provider"])
                    self.assertEqual(archived["generation"],historical["generation"])
                    self.assertNotIn(private,canonical(archived))
                self.assertTrue(describe(j,"inspect-session")["latest_binding"])
                commits=[x for x in report["events"] if x["status"]=="committed"]
                self.assertEqual([(x["source"],x["target"]) for x in commits],
                                 [("deepseek","codex"),("codex","deepseek")])
                self.assertTrue(all(x["verified"] and x["material"]=="full_workset" for x in commits))
                for hidden in (first,second,private,topic):
                    self.assertNotIn(hidden,canonical(report))
                self.assertNotIn(private,canonical(self.native.rows()))
                self.assertNotIn(private,canonical([r.data for r in j.items("migration").values()]))
        self.drive(test,respond=mock,extra=(Provider(profile()),))

    def test_M08_revision_frozen_failed_read_and_correction(self):
        started=asyncio.Event()
        proceed=asyncio.Event()
        async def reply(packet,a,q):
            if a.e["provider"]=="codex":
                return "normal"
            if not started.is_set():
                started.set()
                await proceed.wait()
                return canonical(expected(material(q)))
            return '{"open":["only one"]}'
        target=Provider(profile(),reply)
        async def test(j,t,g,p):
            q=invoke(t)
            before=await g.submit(q)
            self.assertTrue(before.usable)
            plan=Transfer(g)
            s=session_key(t,"monolith")
            prior=j.get("session",s)
            call=asyncio.create_task(plan.move(t,"deepseek",q.native["system"]))
            await asyncio.wait_for(started.wait(),5)
            self.assertFalse(g.valid(j.get("unit",before.id).data))
            threads=Threads(j)
            with self.assertRaisesRegex(Rejected,"migration_frozen"):
                threads.revise(t,1,dict(page="not yet"))
            with self.assertRaisesRegex(Rejected,"migration_frozen"):
                threads.transition(t,1,"dormant","not yet")
            value=secrets.token_hex(8)
            await g.inbox.receive(message(t,"change",value))
            proceed.set()
            with self.assertRaisesRegex(Rejected,"correction_in_flight"):
                await call
            self.assertEqual(prior,j.get("session",s))
            self.assertEqual(j.get("migration",t).data["state"],"aborted")
            with self.assertRaisesRegex(Rejected,"continuity_loss"):
                await plan.move(t,"deepseek",q.native["system"])
            self.assertEqual(prior,j.get("session",s))
            self.assertEqual(len(target.calls),2)
            self.assertTrue((await g.submit(q)).usable)
            self.assertIn(value,canonical(p.calls[-1][1]))
            self.assertFalse(j.items("action"))
        self.drive(test,extra=(target,),respond=reply)

    def test_M09_denied_before_proposal_even_for_derived_summary(self):
        target=Provider(profile())
        async def test(j,t,g,p):
            q=invoke(t)
            from dataclasses import replace
            ident=await g.inbox.receive(replace(message(t,"original","Synthetic confidential input"),
                                                domain="slack"))
            receipt=await g.submit(q)
            self.assertFalse(list(g.inbox.relevant(t)))
            self.assertIn("slack",j.get("unit",receipt.id).domains)
            Threads(j).revise(t,1,dict(page="A derivative"),unit=receipt.id)
            self.assertIn("slack",Threads(j).get(t)[1].domains)
            state=Transfer(g).inspect(t)
            self.assertFalse(state["deepseek"]["eligible"])
            with self.assertRaisesRegex(Rejected,"export_denied"):
                await Transfer(g).move(t,"deepseek",q.native["system"],abbreviated=True)
            self.assertFalse(target.calls)
            self.assertEqual(len(g.ledger.current()),1)
        from pisces_h01.continuity.policy import Backend
        source=Backend("codex","gpt-offline-terra","codex_ephemeral",15,
                       ("synthetic","slack"),max_output=10000)
        self.drive(test,profile=source,extra=(target,))

    def test_X1_X3_same_model_generation_and_abbreviation(self):
        async def mock(packet,a,q):
            if packet.manifest["read_test"]:
                return canonical(expected(material(q)))
            return "native response"
        async def test(j,t,g,p):
            q=invoke(t)
            old=await g.submit(q)
            previous=j.get("unit",old.id).data
            plan=Transfer(g)
            marker=secrets.token_hex(9)
            Threads(j).revise(t,1,dict(open=[marker,"other"],page="excerpt"))
            first=await plan.move(t,"codex",q.native["system"],abbreviated=True)
            self.assertNotIn(marker,canonical(p.calls[-1][1]))
            self.assertIn("summary_only",canonical(p.calls[-1][1]))
            self.assertEqual(j.get("unit",first).data["generation"],previous["generation"]+1)
            after=await g.submit(q)
            self.assertTrue(after.usable)
            self.assertNotIn(marker,canonical(p.calls[-1][1]))
            whole=await plan.move(t,"codex",q.native["system"])
            self.assertIn(marker,canonical(p.calls[-1][1]))
            for stale in (whole,after.id):
                with self.assertRaisesRegex(Rejected,"semantic_source"):
                    Threads(j).revise(t,2,dict(page="unauthorized"),unit=stale)
            self.assertEqual(len(g.ledger.current()),4)
        self.drive(test,respond=mock)
