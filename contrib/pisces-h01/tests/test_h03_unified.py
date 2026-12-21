"""Offline end-to-end native first replies. No external transport."""
from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical, hashed, Rejected
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from test_managed_native import bash
import test_managed_direct as base


class Unified(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post

    def exercise(self,body):
        async def run(j,t,g,p):
            requests=[]
            async def model(packet,activity,wire):
                role=packet.envelope["role"]
                if role=="recap":
                    return canonical(dict(summary="Reading.",themes=[],step_ids=[]))
                self.assertEqual(role,"monolith")
                self.assertEqual(packet.envelope["thread"],t)
                self.assertNotIn("Only the responder handles immediate replies.",wire["system"])
                requests.append(packet.envelope["request"])
                if len(requests)<=2:
                    self.assertIn("harbour marker",packet.raw.decode())
                    self.assertEqual(packet.manifest["communication"]["operation"],"reply")
                    self.assertFalse(self.native.rows("reply_claim"))
                    return bash("continuity read" if len(requests)==1 else literal("reply",body))
                return bash("FINAL='continue reading'")
            p.respond=model
            async with Host(g,self.native) as host:
                with self.assertRaisesRegex(Rejected,"unified_scope"):
                    Paired(host,self.store,self.start,synthetic_unified=True)
                dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
                ident=self.post("harbour marker")
                await dm.poll()
                with self.assertRaises(Rejected):
                    await dm.respond()
                result=await host.step(t)
                row=j.get("reply",ident).data
                self.assertEqual(row["state"],"no_reply" if body=="NO_REPLY" else "simulated",
                                 (result,[(v.data["state"],v.data.get("reason")) for v in j.items("action").values()]))
                self.assertEqual(row["unit"],requests[1])
                self.assertEqual(len(self.native.rows("reply_claim")),int(body!="NO_REPLY"))
                self.assertGreaterEqual(len(requests),3)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_lookup_then_reply(self):
        self.exercise("The harbour is open.")

    def test_decline(self):
        self.exercise("NO_REPLY")

    def test_active_burst_uses_current_view_and_no_competing_share(self):
        from continuity_fixture import invoke
        from pisces_h01.continuity.threads import Threads
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                other=Threads(j).open("Other work")
                dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
                self.post("First question")
                await dm.poll()
                latest=self.post("Second question")
                await dm.poll()
            self.assertTrue((await g.submit(invoke(t))).usable)
            marker=p.calls[-1][0].manifest
            self.assertEqual(marker["first_reply"]["ticket"],latest)
            shared=[x for x in marker["included"] if x["kind"]=="shared_working_memory"]
            self.assertEqual([x["view"]["reply"] for x in shared],[latest])
            self.assertTrue((await g.submit(invoke(other))).usable)
            self.assertNotIn("communication",p.calls[-1][0].manifest)
            self.assertFalse(self.native.rows("reply_claim"))
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,initiative_limit=1,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_old_author_cannot_reclaim_or_close_another_lease(self):
        from pisces_h01.continuity.cognitiond import Cognition
        from pisces_h01.continuity.direct import Reply
        from pisces_h01.continuity.journal import uuid4
        from pisces_h01.continuity.threads import Threads
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                other=Threads(j).open("Available work")
                dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
                ticket=self.post("Which edition?")
                await dm.poll()
                owner=Cognition(host,direct=dm)
                self.assertEqual(owner.status()["mailbox"],1)
                old=Reply(dm,j.get("reply",ticket).data)
                await dm.assign(other)
                with self.assertRaisesRegex(Rejected,"superseded"):
                    old.check()
                with self.assertRaisesRegex(Rejected,"superseded"):
                    await dm.assign(t,expected=ticket)
                self.assertEqual(j.get("reply",ticket).data["author"],other)
                lease=uuid4()
                await dm.transition(ticket,("queued",),"composing",lease=lease,unit=uuid4())
                await old.close(None,1)
                self.assertEqual(j.get("reply",ticket).data["state"],"composing")
                self.assertFalse(dm.ready())
                self.assertEqual(owner.status()["mailbox"],1)
                await dm.recover()
                self.assertEqual(owner.status()["mailbox"],0)
                row=j.get("reply",ticket).data
                self.assertEqual((row["state"],row["reason"],row["lease"]),("failed","claim_lost",None))
                self.assertFalse(dm.ready() or self.native.rows("reply_claim"))
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_scheduler_while_resting_and_grouping(self):
        from pisces_h01.continuity.cognitiond import Cognition
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                first=self.post("Old question")
                await dm.poll()
                second=self.post("Current question")
                await dm.poll()
                owner=Cognition(host,direct=dm)
                owner.until_rest=g.controls.monotonic()+120
                host.authorize=owner.authorize
                async def model(pkt,activity,wire):
                    if pkt.envelope["role"]=="recap":
                        return canonical(dict(summary="Reading.",themes=[],step_ids=[]))
                    if len(p.calls)==1:
                        self.assertIn("Current question",pkt.raw.decode())
                        return bash(literal("reply","I checked the latest one."))
                    return bash("FINAL='resume'")
                p.respond=model
                await owner.opportunity()
                self.assertIsNotNone(owner.foreground)
                await owner.foreground
                await owner.finish()
                self.assertEqual(j.get("reply",first).data["state"],"dropped")
                self.assertEqual(j.get("reply",second).data["state"],"simulated")
                self.assertEqual(p.peak,1)
                self.assertGreater(len(p.calls),1)
                self.assertEqual({pkt.envelope["thread"] for pkt,_ in p.calls},{t})
                self.assertFalse(any(pkt.envelope["role"]=="responder" for pkt,_ in p.calls))
                self.assertIn("I checked the latest one.",p.calls[1][0].raw.decode())
                from pisces_h01.continuity import feedback
                address=j.get("reply",second).data["ticket"]["address"]
                history,_=feedback.recall(j,g.grant,hashed(address))
                previous,=[x for x in history["exchanges"] if x["id"]==first]
                self.assertEqual(previous["received"],"Old question")
                self.assertEqual(previous["parts"],[dict(state="dropped",index=1,purpose="reply",
                                                         reason="grouped")])
                self.assertFalse(feedback.recall(j,g.grant,hashed("another"))[0]["exchanges"])
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_exhausted_reader_leaves_unclaimed_mail_for_an_available_thread(self):
        from continuity_fixture import Provider, invoke
        from pisces_h01.continuity.cognitiond import Cognition
        from pisces_h01.continuity.policy import MIXED
        from pisces_h01.continuity.providers.tariff import companion
        from pisces_h01.continuity.sessions import session_key
        from pisces_h01.continuity.threads import Threads
        async def run(j,t,g,terra):
            other=Threads(j).open("Another open book")
            g.sessions.bind(invoke(other,preferred_backend="codex"))
            self.assertTrue((await g.submit(invoke(t,preferred_backend="deepseek"))).usable)
            self.assertEqual(g.ledger.report()["providers"]["deepseek"]["left"],0)
            key=session_key(t,"monolith")
            prior=j.get("session",key).ref
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
                ticket=self.post("What is on that page?")
                await dm.poll()
                self.assertEqual(j.get("reply",ticket).data["author"],t)
                owner=Cognition(host,direct=dm)
                host.authorize=owner.authorize
                async def model(pkt,activity,wire):
                    if pkt.envelope["role"]=="recap":
                        return canonical(dict(summary="Reading.",themes=[],step_ids=[]))
                    self.assertEqual((pkt.envelope["role"],pkt.envelope["thread"]),("monolith",other))
                    if "first_reply" in pkt.manifest:
                        self.assertEqual(pkt.manifest["first_reply"]["ticket"],ticket)
                        self.assertIn("What is on that page?",pkt.raw.decode())
                        return bash(literal("reply","A small lighthouse."))
                    return bash("FINAL='resume'")
                terra.respond=model
                await owner.opportunity()
                self.assertIsNotNone(owner.foreground)
                await owner.foreground
                await owner.finish()
                row=j.get("reply",ticket).data
                self.assertEqual((row["state"],row["author"]),("simulated",other))
                self.assertEqual(len(self.native.rows("reply_claim")),1)
                self.assertEqual(j.get("session",key).ref,prior)
                self.assertEqual(len(g.providers["deepseek"].calls),1)
                self.assertFalse(dm.ready() or g.ledger.pending())
        self.drive(run,calls=8,paired_dm=True,policy_version=MIXED,options=dict(workspace=True),
                   extra=(Provider(companion(1,"synthetic")),),duration=240000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True,image_cognition=True))

    def test_one_wake_per_version_without_forcing_a_decision(self):
        from pisces_h01.continuity.cognitiond import Cognition
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                owner=Cognition(host,direct=dm)
                host.authorize=owner.authorize
                owner.until_rest=g.controls.monotonic()+120
                async def model(pkt,activity,wire):
                    if pkt.envelope["role"]=="recap":
                        return canonical(dict(summary="Reading.",themes=[],step_ids=[]))
                    self.assertEqual(pkt.envelope["role"],"monolith")
                    self.assertEqual(pkt.manifest["first_reply"]["ticket"],latest)
                    return bash("FINAL='I am still considering this.'")
                p.respond=model
                for n,text in enumerate(("Which edition?","What about the other one?"),1):
                    latest=self.post(text)
                    await dm.poll()
                    await owner.opportunity()
                    self.assertIsNotNone(owner.foreground)
                    await owner.foreground
                    await owner.finish()
                    self.assertEqual(j.get("reply",latest).data["state"],"queued")
                    self.assertFalse(self.native.rows("reply_claim"))
                    await owner.opportunity()
                    self.assertIsNone(owner.foreground)
                    self.assertEqual(owner.started,n)
                g.controls.stop("stop",role="monolith")
                self.assertEqual(owner.stop_reason(),"monolith_stopped")
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,rounds=4,rest_ms=300_000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_arrival_during_work_then_supersession(self):
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                ids=[]
                async def model(pkt,activity,wire):
                    if len(p.calls)==1:
                        ids.append(self.post("Look east"))
                        await dm.poll()
                        return bash("continuity read")
                    ids.append(self.post("Look west instead"))
                    await dm.poll()
                    return bash(literal("reply","East."))
                p.respond=model
                await host.step(t)
                self.assertEqual(len(ids),2)
                self.assertEqual(p.calls[1][0].manifest["first_reply"]["ticket"],ids[0])
                self.assertFalse(self.native.rows("reply_claim"))
                self.assertFalse(base.Direct.count(self))
                self.assertEqual(dm.ready()[-1]["id"],ids[1])
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_edit_then_delete_without_claim(self):
        from test_slack_changes import Revisions
        self.advance=lambda:Revisions.advance(self)
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start,route=lambda _:((t,),()))
                original=self.post("East inlet")
                await dm.poll()
                msg=self.web.items[-1]
                Revisions.edit(self,msg,"West inlet")
                await dm.poll()
                edited,=dm.ready()
                self.assertEqual(j.get("reply",original).data["reason"],"edited")
                async def model(pkt,activity,wire):
                    self.assertEqual(pkt.manifest["first_reply"]["ticket"],edited["id"])
                    self.web.items.pop()
                    self.web.items.append(dict(type="message",subtype="message_deleted",
                        hidden=True,deleted_ts=msg["ts"],ts=self.advance(),previous_message=msg))
                    await dm.poll()
                    return bash(literal("reply","West."))
                p.respond=model
                await host.step(t)
                self.assertEqual(j.get("reply",edited["id"]).data["reason"],"deleted")
                self.assertFalse(dm.ready() or self.native.rows("reply_claim"))
                self.assertEqual(base.Direct.count(self),0)
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))
