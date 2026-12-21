"""M3. Native DM -> durable input -> real responder -> upstream outbound -> guarded simulated post."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import secrets
import tempfile
from unittest.mock import patch

from continuity_fixture import AsyncCase, message
from native import Native
from pisces_h01.codec import Rejected, canonical
from pisces_h01.config import Control, write_private
from pisces_h01.continuity.actions import Job
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
from sandbox import slack_pair, slack_api
from test_slack_pair import FakeWeb, OWNER, BINDING, synthetic
from test_managed_native import bash, until


def nonce(size):
    """Independent random letters. Digit runs are a separately tested outbound refusal."""
    return secrets.token_hex(size).translate(str.maketrans("0123456789","ghijklmnop"))


class Direct(AsyncCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name)
        self.native = n = Native(self.home,personal=True)
        self.addCleanup(self.native.stop)
        self.root = n.root
        self.control = Control.create(self.home/"private", n.id, self.root,
                                      dict(h01_enabled=True,identity_scope="single_user"))
        shelf = n.id/"library"
        shelf.mkdir(mode=0o700)
        write_private(shelf/"draft.md",b"An unrelated anthology kept private.")
        self.time = 1796600005
        self.start = self.time-4
        self.web = FakeWeb()
        self.store = s = slack_pair.Store(self.home/"operator",rpc=self.web,clock=lambda:self.time)
        with s.locked(creating=True):
            write_private(s.owner,canonical(OWNER).encode())
            write_private(s.creds,canonical(dict(token=synthetic(),binding=BINDING,
                                                after=f"{self.start}.000001")).encode())

    def post(self,body):
        self.time += 4
        row = dict(user=OWNER["user"],type="message",text=body,ts=f"{self.time}.000123")
        self.web.items.append(row)
        return slack_api.exchange_id(BINDING,row["ts"])

    def count(self):
        return len(list(self.store.root.glob("reserved-*")))

    def test_M01_C01_C13_C17_inbox_replies_during_rest_focus_inherits(self):
        from support import Clock
        from pisces_h01.codec import millis
        from pisces_h01.continuity.journal import Journal
        from pisces_h01.continuity.scheduler import Scheduling
        clock=Clock()
        clock.t=millis()
        mono=lambda:clock.t/1000
        journal=Journal(self.control,clock=clock,monotonic=mono)
        marker="grape"+secrets.token_hex(8)
        async def scenario(j,t,g,p):
            roles=[]
            async def mock(pkt,a,q):
                role=pkt.envelope["role"]
                roles.append(role)
                if role=="responder":
                    self.assertIn(marker,pkt.raw.decode())
                    return "The other book is here."
                if role=="notes":
                    return "They brought a second version."
                if role=="recap":
                    return canonical(dict(summary="A second book.",themes=[],step_ids=[]))
                if roles.count("monolith")==1:
                    return bash("FINAL='page one'")
                item=json.loads(q["messages"][-1]["content"].split("\n",1)[1])
                rows=[x["content"] for x in item["deltas"] if x["source"]=="paired.dm"]
                self.assertEqual(rows,[marker])
                received,=item["paired_feedback"]["recent"]
                self.assertTrue(received["received_in_deltas"])
                self.assertEqual(received["parts"][0]["text"],"The other book is here.")
                self.assertEqual(received["parts"][0]["state"],"simulated")
                return bash("printf %s '"+rows[0]+"' > inherited\nFINAL='page two'")
            p.respond=mock
            receipts=[]
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                async def wait(seconds):
                    if not receipts:
                        self.assertEqual(owner.ended,1)
                        ident=self.post(marker)
                        await until(lambda:j.get("reply",ident) and
                                    j.get("reply",ident).data["state"]=="simulated",32)
                        receipts.append(j.get("reply",ident).data)
                        self.assertEqual(owner.started,1)
                        self.assertGreater(owner.status()["rest_ms"],0)
                        await until(lambda:not h.launches)
                    clock.advance(max(1,round(seconds*1000)))
                    await asyncio.sleep(0)
                owner=Cognition(h,direct=dm,wait=wait)
                result=await owner.run()
                self.assertEqual(result["phase"],"rounds",result)
                self.assertEqual((result["failures"],result["mailbox"]),([],0))
                self.assertEqual(len(receipts),1)
                self.assertEqual(self.count(),1)
                self.assertEqual((self.native.work/"inherited").read_text(),marker)
                self.assertEqual([x for x in roles if x!="recap"],
                                 ["monolith","responder","notes","monolith"])
                self.assertEqual(g.arbiter.snapshot(),j.get("focus",j.grant).data)
                self.assertEqual(owner.arbiter.snapshot(),j.get("focus","period").data)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
        self.drive(scenario,paired_dm=True,rounds=2,rest_ms=300_000,options=dict(workspace=True),
                   clock=dict(now=clock,monotonic=mono),journal=journal,duration=660000,
                   scheduling=Scheduling(projection_ms=60000))

    def test_M11_C13_C14_local_limit_keeps_actions_mail_and_next_round(self):
        from support import Clock
        from pisces_h01.codec import millis
        from pisces_h01.continuity.journal import Journal,uuid4
        from pisces_h01.continuity.ledger import bound_receipt
        from pisces_h01.continuity.native import terminal_limit
        from pisces_h01.continuity.scheduler import Scheduling
        clock=Clock()
        clock.t=millis()
        mono=lambda:clock.t/1000
        journal=Journal(self.control,clock=clock,monotonic=mono)
        async def scenario(j,t,g,p):
            roles=[]
            async def model(packet,activity,prompt):
                e=packet.envelope
                role=e["role"]
                roles.append(role)
                if role=="recap":
                    return canonical(dict(summary="Previous chapter",themes=[],step_ids=[]))
                if role=="notes":
                    return "The book has several chapters."
                if role=="responder":
                    self.assertEqual(e["receive"],2048)
                    return "Your question arrived."
                self.assertEqual(e["receive"],15000)
                n=roles.count("monolith")
                if n==1:
                    return bash("printf visible > saved")
                if n==2:
                    return bound_receipt(packet,"rejected",activity=uuid4(),effective=e["effort"],
                        reason="output_limit",retries=0,usage=dict(in_tok=984,out_tok=15001,think_tok=14500))
                return bash("cat saved > continued\nFINAL='The first sentence survived.'")
            p.respond=model
            receipts=[]
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                async def wait(s):
                    if not receipts:
                        self.assertEqual(owner.ended,1)
                        self.assertEqual(j.get("queue",t).data["finish"],"output_limit")
                        item=[u.data for u in j.items("unit").values() if u.data["state"]=="rejected"]
                        self.assertEqual(len(item),1)
                        self.assertTrue(terminal_limit(item[0]))
                        seal=j.get("service",item[0]["segment"],required=True).data
                        self.assertEqual((seal["code"],seal["errors"],seal["reason"]),(0,[],"output_limit"))
                        for change in (dict(accounting="unknown"),dict(presented=None),
                                 dict(receipt=dict(item[0]["receipt"],remote_end=False)),
                                 dict(receipt=dict(item[0]["receipt"],reason="invalid_response"))):
                            self.assertFalse(terminal_limit(dict(item[0],**change)))
                        ident=self.post("The rest of the chapter?")
                        await until(lambda:j.get("reply",ident) and
                                    j.get("reply",ident).data["state"]=="simulated",32)
                        receipts.append(ident)
                        await until(lambda:not h.launches)
                    clock.advance(max(1,round(s*1000)))
                    await asyncio.sleep(0)
                owner=Cognition(h,direct=dm,wait=wait)
                result=await owner.run()
                self.assertEqual((result["phase"],result["failures"],result["ended"]),("rounds",[],2))
                self.assertEqual((len(receipts),self.count()),(1,1))
                self.assertEqual((self.native.work/"continued").read_text(),"visible")
                self.assertEqual([r for r in roles if r!="recap"],
                                 ["monolith","monolith","responder","notes","monolith"])
                self.assertEqual(len(j.items("action")),2)
                self.assertGreater(g.ledger.report()["providers"]["codex"]["known"]["out_tok"],15001)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
        self.drive(scenario,paired_dm=True,rounds=2,rest_ms=300_000,options=dict(workspace=True),receive=15000,
                   clock=dict(now=clock,monotonic=mono),journal=journal,duration=660000,
                   scheduling=Scheduling(projection_ms=60000))

    def test_M03_M06_C10_C11_cursor_loss_claim_and_immediate_delivery(self):
        async def run(j,t,g,p):
            faults = []
            async def reply(pkt,activity,q):
                if pkt.envelope["role"]=="notes":
                    self.assertEqual(self.count(),1)
                    self.assertFalse((self.native.id/"memories/.person-notes.lock").exists())
                    return "The reader likes short poems."
                self.assertEqual(len(self.native.rows("reply_claim")),1)
                return "Clouds in the river."
            p.respond = reply
            def before():
                if not faults:
                    faults.append(True)
                    raise OSError("cursor_io")
            async with Host(g,self.native) as h:
                dm = Paired(h,self.store,self.start,after_durable=before)
                token = self.post("I brought a poem.")
                with self.assertRaises(OSError):
                    await dm.poll()
                self.assertTrue(j.get("reply",token))
                self.assertFalse((self.store.root/"cursor").exists())
                self.assertFalse(dm.web_allowed())
                self.time+=3
                self.assertEqual(await dm.poll(),token)
                self.assertEqual(len(self.native.rows("message")),1)
                self.assertEqual(len(j.items("inbox")),1)
                self.assertEqual(len(self.native.rows("reply_claim")),0)
                # Advance past the *old* TTL without holding a claim or a transport lease.
                self.time+=302
                res = await dm.respond()
                self.assertEqual((res.code,res.errors),(0,[]),res)
                state = j.get("reply",token).data
                self.assertEqual(state["state"],"simulated",state)
                self.assertEqual(len(self.native.rows("delivery")),1)
                self.assertEqual([u.envelope["role"] for u,_ in p.calls],["responder","notes"])
                self.assertLess(j.get("unit",res.units[0]).data["ended_at"],state["ended"])
                self.assertLessEqual(state["ended"],j.get("unit",res.units[1]).data["presented"])
                self.assertEqual(self.count(),1)
                self.assertIsNone(await dm.respond())
                await dm.recover()
                self.assertEqual(await dm.poll(),None)
                self.assertIsNone(await dm.respond())
                with session(self.control) as r:
                    r.drain()
                    self.assertEqual(r.db.execute("SELECT count(*) FROM messages").fetchone()[0],1)
                    self.assertEqual(r.db.execute("SELECT SUM(contact) FROM accounts").fetchone()[0],0)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
                self.assertFalse(any(OWNER["user"] in x.raw.decode() for x,_ in p.calls))
                self.assertEqual(len(self.native.rows("message")),2)
                self.assertTrue(list((self.native.id/"memories").glob("*_person-*.md")))
        self.drive(run,paired_dm=True)
        self.assertEqual(len(replay(self.control).items("reply")),1)

    def test_C04_C05_C11_simulated_correction_at_compose_and_send(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                d = Paired(h,self.store,self.start)
                first = self.post("Separate the two books"); await d.poll()
                change = secrets.token_hex(4)
                async def mock(pkt,a,q):
                    if len(p.calls)==1:
                        self.post("Correction "+change)
                        await d.poll()
                        return "I read the first."
                    if pkt.envelope["role"]=="notes":
                        return "There were three books."
                    if len(p.calls)==2:
                        self.assertIn(change,pkt.raw.decode())
                        return "Second attempt."
                    return "All three together."
                p.respond = mock
                result = await d.respond()
                self.assertTrue(result.errors)
                self.assertEqual(j.get("reply",first).data["state"],"dropped")
                self.assertFalse(self.count())
                old = d.ready()[0]["id"]
                # A correction immediately before delivery must fence even an already written row.
                transition = d.transition
                async def change_before(i,prev,status,**kwargs):
                    v = await transition(i,prev,status,**kwargs)
                    if status=="delivering" and i==old:
                        self.post("Actually all three together")
                        await d.poll()
                    return v
                d.transition = change_before
                await d.respond()
                self.assertFalse(self.count())
                self.assertNotEqual(j.get("reply",old).data["state"],"sent")
                d.transition = transition
                newest = d.ready()[0]["id"]
                result = await d.respond()
                self.assertEqual(result.code,0,result)
                self.assertEqual(j.get("reply",newest).data["state"],"simulated")
                self.assertEqual(self.count(),1)
                self.assertFalse(d.ready())
                self.assertEqual(len(j.items("inbox")),3)
                self.assertFalse(d.web_allowed())
        self.drive(scenario,paired_dm=True)

    def test_M02_M04_M06_C01_C02_C03_C04_C10_complete_native_timeline(self):
        # Hold a real read response in transit until the simultaneous DM is handled.
        # A fixed sleep can expire during the 50 durable ingests on slower disks.
        reading, resume = asyncio.Event(), asyncio.Event()
        job_tool = Job.job_tool
        async def delayed_read(job, request):
            result = await job_tool(job, request)
            if request["op"]=="read":
                reading.set()
                await asyncio.wait_for(resume.wait(),35)
            return result

        async def scenario(j,t,g,p):
            b = Threads(j).open("A different subject")
            x,y = secrets.token_hex(4),secrets.token_hex(4)
            Threads(j).revise(t,1,dict(open=[x,y]))
            color = secrets.token_hex(4)
            outcome = "The revision is "+nonce(5)+"."
            trip = asyncio.Event()
            release = asyncio.Event()
            async def mock(pkt,a,q):
                e = pkt.envelope
                if e["role"]=="responder":
                    self.assertIn(color,pkt.raw.decode())
                    return outcome
                if e["role"]=="notes":
                    return "The reading was corrected."
                if e["thread"]==b:
                    trip.set()
                    await release.wait()
                    return bash("FINAL='separate'")
                calls = [u for u,_ in p.calls if u.envelope["thread"]==t]
                material = json.loads(q["messages"][-1]["content"].split("\n",1)[1])
                self.assertEqual(material["focus"]["workset"]["material"]["open"],[x,y])
                if len(calls)==1:
                    return bash("continuity read >/dev/null\ncat book")
                self.assertIn(color,pkt.raw.decode())
                # The provider reads random workset material and the real observation.
                observations=[r["content"] for r in material["deltas"] if r["source"]=="paired.dm"]
                pair,=material["paired_feedback"]["recent"]
                sent,=pair["parts"]
                self.assertTrue(pair["received_in_deltas"])
                self.assertEqual(sent["state"],"simulated")
                self.assertEqual(sent["text"],outcome)
                record=observations[0]+" "+material["focus"]["workset"]["material"]["open"][1]+" "+sent["text"]
                return bash("printf '%s' '"+record+"' > next\nFINAL='for later'")
            (self.native.work/"book").write_text(x)
            p.respond=mock
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start,route=lambda _:((t,),("reading",)))
                research=asyncio.create_task(h.step(t,dependencies=("reading",)))
                await asyncio.wait_for(reading.wait(),25)
                self.assertTrue(any(r.data["state"]=="running" for r in j.items("action").values()))
                other=asyncio.create_task(h.step(b))
                await asyncio.wait_for(trip.wait(),15)
                msg="The condition is "+color
                token=self.post(msg)
                try:
                    await dm.poll()
                    await g.inbox.ingest([message(b,i,"other") for i in range(50)])
                    handling=asyncio.create_task(dm.respond())
                    handling.add_done_callback(lambda _: resume.set())
                    await until(lambda:g.queue,10)
                    self.assertEqual(g.active.e["thread"],b)
                    self.assertEqual(len(g.inbox.rows()),51)
                    self.assertFalse(self.native.rows("reply_claim"))
                    self.assertTrue(any(u.data["state"]=="running" for u in j.items("action").values()))
                finally:
                    release.set()
                reply,a,second=await asyncio.gather(handling,research,other)
                self.assertEqual((reply.code,a.code,second.code),(0,0,0),(reply,a,second))
                self.assertEqual((self.native.work/"next").read_text(),msg+" "+y+" "+outcome)
                self.assertEqual(self.count(),1)
                self.assertEqual(p.peak,1)
                self.assertTrue(h.hints.get("responder",0))
                event=j.get("reply",token).data
                original=j.get("action",a.jobs[0]).data
                resumed=j.get("unit",a.units[-1]).data
                concurrent=j.get("unit",second.units[0]).data
                self.assertTrue(original["started"]<concurrent["presented"]<=event["received"]<
                                concurrent["ended_at"]<=event["claimed"]<event["ended"]<
                                original["ended"]<resumed["presented"])
                self.assertEqual(resumed["thread"],t)
                self.assertEqual(event["state"],"simulated")
                self.assertIn(event["source"],resumed["manifest"]["shown"])
                shown=[j.get("inbox",i).data["observation"]["source"]
                       for i in resumed["manifest"]["shown"]]
                self.assertIn("past.command",shown)
                self.assertTrue(original["result"])
                if "H01_EVIDENCE" in os.environ:
                    data=dict(calls=len(p.calls),max_compute=p.peak,inbox=len(g.inbox.rows()),
                        thread=t,simulated=True,started=original["started"],
                        other_started=concurrent["presented"],received=event["received"],
                        other_returned=concurrent["ended_at"],claim=event["claimed"],
                        submit=event["delivery"],simulated_end=event["ended"], first_end=original["ended"],
                        first_state=original["state"],resumed=resumed["presented"],
                        reply_proof=event["notice"],digest=event["body_hash"],
                        input_pair=next(k for k in resumed["manifest"]["included"]
                            if k["kind"]=="paired_feedback"),
                        next_native_action_includes_answer=True,
                        requests=[dict(thread=u.envelope["thread"],role=u.envelope["role"],
                                  input_hash=u.envelope["payload_hash"]) for u,_ in p.calls])
                    (Path(os.environ["H01_EVIDENCE"])/"native-continuity.json").write_text(
                        json.dumps(data,indent=2)+"\n")
        with patch.object(Job,"job_tool",delayed_read):
            self.drive(scenario,paired_dm=True,tool_seconds=45)

    def test_C11_C15_no_reply_disabled_history_gap_not_silence(self):
        async def run(j,t,g,p):
            async def mock(*_):
                return "NO_REPLY"
            p.respond=mock
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.web.gap=True
                self.post("A previous message.")
                with self.assertRaisesRegex(Rejected,"history_gap"):
                    await dm.poll()
                self.assertFalse(dm.ready())
                self.assertFalse((self.store.root/"cursor").exists())
                self.assertFalse(dm.web_allowed())
                self.web.gap=False
                self.time+=3
                one=await dm.poll()
                await dm.respond()
                self.assertEqual(j.get("reply",one).data["state"],"no_reply")
                self.post("second")
                two=await dm.poll()
                self.store.disabled.touch()
                with self.assertRaisesRegex(Rejected,"slack_disabled"):
                    await dm.respond()
                self.assertEqual(j.get("reply",two).data["state"],"queued")
                self.assertEqual(self.count(),0)
                self.assertEqual(len(p.calls),1)
        self.drive(run,paired_dm=True)

    def test_M02_C13_C14_last_inflight_observes_input_without_purchasing_a_reply(self):
        async def scenario(j,t,g,p):
            marker="late-"+secrets.token_hex(8)
            got=[]
            async def mock(packet,a,q):
                self.assertEqual(g.ledger.remaining(),0)
                msg=self.post(marker)
                got.append(msg)
                await until(lambda:j.get("reply",msg),12)
                self.assertEqual(j.get("reply",msg).data["state"],"queued")
                return bash("FINAL='end of this interval'")
            p.respond=mock
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                owner=Cognition(h,direct=dm)
                summary=await owner.run()
            self.assertEqual(summary["phase"],"budget",summary)
            self.assertEqual((len(got),summary["unanswered"],len(p.calls)),(1,1,1))
            record=j.get("reply",got[0]).data
            self.assertEqual(record["state"],"dropped")
            self.assertEqual(record["reason"],"grant_ended_before_composition")
            self.assertEqual(j.get("inbox",record["source"]).data["observation"]["content"],marker)
            self.assertEqual(self.count(),0)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(scenario,calls=1,paired_dm=True,options=dict(workspace=True))
