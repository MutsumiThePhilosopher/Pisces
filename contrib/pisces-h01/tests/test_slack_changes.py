"""DM page order, revisions, explicit tombstones, crash-safe cursor and stale proposals."""
from continuity_fixture import AsyncCase
from pisces_h01.codec import Rejected
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
import test_managed_direct as base
from test_managed_messages import info
from test_slack_pair import OWNER


class Revisions(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def advance(self):
        self.time+=4
        return f"{self.time}.055500"

    def edit(self,current,body):
        current.update(text=body,edited=dict(user=OWNER["user"],ts=self.advance()))

    def test_M05_C11_one_page_edit_during_compose(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                d=Paired(h,self.store,self.start)
                a=self.post("Which group?")
                b=self.post("The first group.")
                x=self.web.items[-1]
                self.web.items.reverse()
                self.assertEqual(await d.poll(),b)
                self.assertEqual([r["id"] for r in d.ready()],[a,b])
                self.assertEqual(len([x for x in self.web.calls if x[0]=="conversations.history"]),1)
                seen=[]
                async def reply(pkt,activity,q):
                    if pkt.envelope["role"]=="notes":
                        return "The order was corrected."
                    seen.append(info(q)["deltas"])
                    if len(seen)==1:
                        self.edit(x,"The third group.")
                        await d.poll()
                        return "It was the first group."
                    return "It was the third group."
                p.respond=reply
                await d.respond()
                self.assertEqual(self.count(),0)
                self.assertEqual(j.get("reply",a).data["reason"],"grouped")
                self.assertEqual(j.get("reply",b).data["state"],"dropped")
                self.assertEqual(len(d.ready()),1)
                current=d.ready()[0]
                self.assertEqual(current["segment"],b)
                self.assertNotEqual(current["id"],b)
                await d.respond()
                self.assertEqual(self.count(),1)
                self.assertEqual([r["content"] for r in seen[0]],["Which group?","The first group."])
                self.assertEqual([(r["phase"],r["content"]) for r in seen[1]],
                                 [("edited","The third group.")])
                self.assertEqual(j.get("reply",current["id"]).data["state"],"simulated")
                self.advance()
                self.assertIsNone(await d.poll())
                self.assertEqual(len(j.items("inbox")),3)
                self.assertEqual(len(g.inbox.rows(current=True)),2)
                self.assertEqual(g.inbox.deps.version(CONVERSATION),3)
                self.assertEqual(len(self.native.rows("delivery")),1)
                self.assertNotIn("group",(self.store.root/"cursor").read_text())
        self.drive(scenario,paired_dm=True)
        self.assertEqual(len(replay(self.control).items("inbox")),3)

    def test_M02_M05_C11_absence_tombstone_and_unrelated_question(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                d=Paired(h,self.store,self.start)
                a=self.post("What was the topic?")
                b=self.post("Separate question.")
                x=self.web.items[-1]
                await d.poll()
                self.advance()
                self.web.items.pop()
                self.assertIsNone(await d.poll())
                self.assertEqual(len(d.ready()),2)
                self.assertEqual(g.inbox.deps.version(CONVERSATION),2)
                self.web.items.append(dict(type="message",subtype="message_deleted",hidden=True,
                   deleted_ts=x["ts"],ts=self.advance(),previous_message=x))
                self.assertIsNotNone(await d.poll())
                self.assertEqual([r["id"] for r in d.ready()],[a])
                self.assertEqual(j.get("reply",b).data["reason"],"deleted")
                self.assertEqual(j.get("reply",a).data["version"],3)
                self.assertEqual(len(self.native.rows("message")),2)
                latest=g.inbox.rows(current=True)[-1][1].data["observation"]
                self.assertEqual((latest["segment"],latest["phase"]),(b,"deleted"))
                self.assertNotIn("Separate",latest["content"])
                self.advance()
                self.assertIsNone(await d.poll())
                self.assertEqual(g.inbox.deps.version(CONVERSATION),3)
                async def quiet(pkt,a,q):
                    deltas=info(q)["deltas"]
                    self.assertEqual([r["phase"] for r in deltas],["final","deleted"])
                    return "NO_REPLY"
                p.respond=quiet
                await d.respond()
                self.assertEqual(self.count(),0)
                self.assertEqual(j.get("reply",a).data["state"],"no_reply")
        self.drive(scenario,paired_dm=True)

    def test_M05_C10_C15_restarted_cursor_duplicate_revision_and_gap(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                d=Paired(h,self.store,self.start)
                prior=self.post("Earlier words")
                x=self.web.items[-1]
                await d.poll()
                self.edit(x,"Correction")
                self.web.items.append(dict(x,ts=self.advance(),user="U00NOBODY"))
                self.web.items.append(dict(x,ts=self.advance(),bot_id="B01NOBODY"))
                self.web.items.append(dict(x,ts=self.advance(),channel="D00ANOTHER"))
                count=[]
                def fail():
                    if not count:
                        count.append(True)
                        raise OSError("cursor_loss")
                d.after_durable=fail
                with self.assertRaises(OSError):
                    await d.poll()
                self.assertEqual(j.get("reply",prior).data["reason"],"edited")
                self.assertEqual(len(d.ready()),1)
                self.advance()
                self.assertEqual(await d.poll(),d.ready()[0]["id"])
                self.assertEqual(len(j.items("inbox")),2)
                self.assertEqual(len(self.native.rows("message")),2)
                self.assertFalse(p.calls)
                x["text"]="Unexpectedly different."
                self.advance()
                with self.assertRaisesRegex(Rejected,"revision_conflict"):
                    await d.poll()
                self.assertFalse(d.web_allowed())
                self.edit(x,"https://example.org/")
                await d.poll()
                self.assertFalse(d.ready())
                latest=g.inbox.rows(current=True)[0][1].data["observation"]
                self.assertEqual((latest["coverage"],latest["phase"]),("missing","gap"))
                self.assertNotIn("example",latest["content"])
                self.assertEqual(self.count(),0)
                self.assertFalse(p.calls)
        self.drive(scenario,paired_dm=True)

    def test_M05_C11_hidden_peer_delete_spoof_and_closed_window(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                d=Paired(h,self.store,self.start)
                stamp=f"{self.start-1}.888800"
                self.web.items.append(dict(type="message",user=OWNER["user"],ts=stamp,text="Prior"))
                ident=self.post("Confirmed")
                item=self.web.items[-1]
                await d.poll()
                self.web.items[-1]=dict(type="message",subtype="tombstone",ts=item["ts"],
                                        user="U00OTHERX")
                self.advance()
                self.assertIsNone(await d.poll())
                self.assertEqual([x["id"] for x in d.ready()],[ident])
                self.web.items[-1].pop("user")
                self.advance()
                await d.poll()
                self.assertEqual(len(j.items("inbox")),2)
                self.assertFalse(d.ready())
                self.assertFalse(p.calls)
                self.time+=10800
                with self.assertRaisesRegex(Rejected,"period_stopped"):
                    await d.poll()
        self.drive(scenario,paired_dm=True)

class SpanInbox(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post

    def test_M05_C13_span_clock_floor_dedup_and_expiry(self):
        from sandbox import slack_gate as gate
        from pisces_h01.continuity.journal import uuid4
        ident=uuid4()
        delivered=[]
        self.enterContext(self.store.locked())
        def read(start,active=None):
            exchange=gate.Exchange(self.store,ident,self.store.allowed,real=False)
            return exchange.begin("reply",period_start=start,active_start=active,
                  revisions=True,inbox=gate.Inbox(),before_claim=self.store.allowed,
                  durable=lambda t,text,*args:delivered.append((t["instance"],text)))
        self.post("Before admission.")
        self.time+=810
        floor=self.time
        msg=self.post("During an outage.")
        origin=self.time-46000
        with self.assertRaisesRegex(Rejected,"period_stopped"):
            read(origin)
        self.assertFalse(any(k=="conversations.history" for k,_ in self.web.calls))
        self.time+=12000
        active=self.time
        self.assertEqual(read(floor,active)[0]["instance"],msg)
        self.assertEqual(delivered,[(msg,"During an outage.")])
        self.time+=4
        self.assertIsNone(read(floor,active))
        self.assertEqual(len(delivered),1)
        self.time=active+10800
        for older,live in ((floor,active),(self.time+1,self.time),
                           (self.time-57600,self.time),(self.time,self.time+1)):
            with self.assertRaisesRegex(Rejected,"period_stopped"):
                read(older,live)
        self.assertFalse(any(k=="chat.postMessage" for k,_ in self.web.calls))
