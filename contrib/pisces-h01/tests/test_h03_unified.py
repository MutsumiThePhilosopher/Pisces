"""Offline end-to-end native first replies. No external transport."""
from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical, Rejected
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
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=240000,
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
