"""Run the native tool and both real mail brokers over an in-process RPC link."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.codec import canonical, hashed, Rejected
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4, replay
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from sandbox import period_mail, slack_gate
from test_managed_native import bash
import test_managed_direct as base


class Dual(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def exercise(self, arm):
        flash=arm in ("flash","late_flash","later_flash")
        late=arm in ("late_terra","late_flash","later_terra","later_flash")
        before_expiry=2 if arm.startswith("later_") else 1
        lost=arm=="lost"
        async def run(j,t,g,terra):
            if flash:
                seeded=await g.submit(invoke(t,preferred_backend="deepseek"))
                self.assertTrue(seeded.usable)
            records=[]
            period=SimpleNamespace(real=False,info=dict(instance=j.instance),started=self.start,
                clock=lambda:self.time,path=self.home,record=lambda k,v:records.append((k,v)))
            async def receive(op,**data):
                client.receive(dict(op=op,**data))
            async def send(op,**data):
                outer.clean()
                outer.receive(dict(op=op,**data))
            authority=SimpleNamespace(grant=g.grant,p=period,controls=g.controls,
                admission=dict(epoch=j.epoch-1),permitted=lambda:True,draining=False,
                port=SimpleNamespace(send=receive))
            outer=period_mail.Mailbox(authority,self.store)
            backend=SimpleNamespace(io=SimpleNamespace(send=send),gate=g,closed=False)
            client=backend.mail=period_mail.Client(backend)
            parts=("I checked the east inlet.","The west side is unverified.")
            if before_expiry==2:
                parts+=("The tide is changing.",)
            code=literal("reply","NO_REPLY" if arm=="decline" else "\n[[next]]\n".join(parts))
            roles=[]
            packets=[]
            async def model(pkt,activity,wire):
                e=pkt.envelope
                roles.append(e["role"])
                packets.append(pkt)
                if e["role"]=="recap":
                    return canonical(dict(summary="Reading.",themes=[],step_ids=[]))
                if len(roles)>1:
                    return bash("FINAL='reading continues'")
                receipt=bound_receipt(pkt,"completed",effective=e["effort"],activity=uuid4(),
                    response=None if flash else bash(code),
                    tools=(dict(id="call_reply",name="sandbox_job",value=code),) if flash else (),
                    usage=dict(in_tok=121,out_tok=58,think_tok=16))
                # No product before the verified presentation of this request.
                outer.authorize(pkt,receipt)
                self.assertFalse(outer.products)
                if flash:
                    def verified(request,digest):
                        if request!=e["request"] or digest!=e["payload_hash"]:
                            raise Rejected("wire_mismatch")
                        return wire["messages"][-1]["content"]
                    authority.providers={"deepseek":SimpleNamespace(service=SimpleNamespace(verified_input=verified))}
                    digest=e["payload_hash"]
                else:
                    from pisces_h01.continuity.providers.compat import render
                    instructions,history=render(pkt,g.grant,False)
                    digest=hashed([instructions,history,e["model"],e["effort"]])
                with self.assertRaisesRegex(Rejected,"wire_mismatch"):
                    outer.confirm_input(pkt,hashed("another wire"))
                outer.authorize(pkt,receipt)
                self.assertFalse(outer.products)
                outer.confirm_input(pkt,digest)
                # Neither an adjacent call nor a different request can mint a lease.
                outer.authorize(pkt,replace(receipt,request=uuid4()))
                outer.authorize(pkt,replace(receipt,tools=receipt.tools+(
                    dict(id="second",name="sandbox_job",value="pwd"),)))
                self.assertFalse(outer.products)
                outer.authorize(pkt,receipt)
                if arm=="stop":
                    authority.draining=True
                return receipt
            for p in g.providers.values():
                p.respond=model
            async with Host(g,self.native) as h:
                dm=Paired(h,None,self.start,link=client)
                token=self.post("What did you find?")
                await dm.poll()
                await dm.assign(t)
                self.assertEqual(outer.latest["instance"],token)
                with self.assertRaises(Rejected):
                    outer.claim(outer.latest,uuid4())
                real_submit=slack_gate.Exchange.submit
                submitted=[]
                def simulate(ex,packet):
                    result=real_submit(ex,packet)
                    submitted.append(packet["body"])
                    self.time+=4
                    if late and len(submitted)==before_expiry:
                        # An admitted post finishes after the worker timer. A later
                        # part must not borrow the first part's admission.
                        clock=g.controls.monotonic
                        g.controls.monotonic=lambda:clock()+g.grant.tool_seconds+4
                    if lost:
                        raise OSError("synthetic receipt loss")
                    return result
                with patch.object(slack_gate.Exchange,"submit",simulate):
                    result=await h.step(t)
                row=j.get("reply",token).data
                if arm=="decline":
                    self.assertEqual(row["state"],"no_reply")
                    self.assertFalse(outer.claimed or outer.products or outer.leases or outer.waiting)
                    self.assertEqual(self.count(),0)
                    self.assertNotIn("responder",roles)
                    await outer.close()
                    return
                if arm=="stop":
                    self.assertIn(packets[0].envelope["request"],outer.products)
                    self.assertEqual(row["state"],"failed")
                    self.assertFalse(outer.claimed or outer.leases or records or self.count())
                    self.assertNotIn("responder",roles)
                    await outer.close()
                    return
                self.assertEqual(row["state"],"unknown" if lost else "simulated",
                    (result,roles,len(outer.products),len(outer.leases),list(outer.status.values()),
                     [(x.data["state"],x.data.get("reason")) for x in j.items("action").values()]))
                self.assertNotIn("responder",roles)
                self.assertEqual(packets[0].envelope["provider"],"deepseek" if flash else "codex")
                self.assertEqual(outer.claimed,row["unit"])
                with self.assertRaises(Rejected):
                    outer.claim(outer.latest,row["unit"])
                self.assertEqual(self.count(),before_expiry if late else 1 if lost else 2)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
                if late:
                    self.assertEqual(len(outer.confirmed),before_expiry)
                    self.assertEqual(submitted,list(parts[:before_expiry]))
                    self.assertEqual([v["index"] for k,v in records if k.startswith("mail-attempt-")],
                                     list(range(1,before_expiry+1)))
                    self.assertEqual(len(j.items("part")),before_expiry-1)
                    self.assertFalse(outer.unknown or dm.outbound.blocked)
                    self.assertNotIn("tool_expired",result.errors)
                    sent=j.get("action",result.jobs[0]).data
                    self.assertEqual((sent["state"],sent["rc"],sent["pending"]),("finished",0,None))
                    receipt,=sent["effects"]
                    self.assertEqual(receipt["operation"],"slack")
                    self.assertEqual(receipt["receipt"],hashed({"purpose":"reply",
                        "parts":["simulated"]*before_expiry+["withheld"],"reason":"tool_expired",
                        "requested":len(parts),"simulation":True}))
                    self.assertEqual(len(self.native.rows("reply_claim")),1)
                    self.assertFalse(g.ledger.pending())
                elif lost:
                    self.assertTrue(dm.outbound.blocked)
                    self.assertTrue(outer.unknown)
                else:
                    self.assertEqual(len(outer.confirmed),2)
                    from pisces_h01.continuity.feedback import read
                    # Read in the original segment. A new segment skips acknowledged groups.
                    stream=read(j,g.grant,replace(invoke(t),segment=packets[0].envelope["segment"]))
                    self.assertEqual([x["text"] for x in stream[0][0]["parts"]],list(parts))
                await outer.close()
        self.drive(run,calls=12,paired_dm=True,reply_parts=before_expiry+1,policy_version=MIXED,
            scheduling=Scheduling(shared_mind=True,unified_agency=True,image_cognition=True),
            extra=(Provider(companion(11 if flash else 6,"synthetic")),),
            options=dict(workspace=True),duration=240000)
        if lost:
            row,=replay(self.control).items("reply").values()
            self.assertEqual(row.data["state"],"unknown")

    def test_terra(self): self.exercise("terra")
    def test_decline(self): self.exercise("decline")
    def test_flash(self): self.exercise("flash")
    def test_late_terra_receipt_does_not_start_second_part(self): self.exercise("late_terra")
    def test_late_flash_receipt_does_not_start_second_part(self): self.exercise("late_flash")
    def test_late_terra_second_receipt_does_not_start_third_part(self): self.exercise("later_terra")
    def test_late_flash_second_receipt_does_not_start_third_part(self): self.exercise("later_flash")
    def test_stop_before_lease(self): self.exercise("stop")
    def test_unknown(self):
        # The simulated loss must reach the real Slack bridge exactly once.
        # Keep its expected transport diagnostic separate from unittest verdicts.
        with self.assertLogs("headlong_slack.outbound",level="ERROR") as captured:
            self.exercise("lost")
        record,=captured.records
        self.assertEqual(record.msg,"chat_postMessage failed for %s")
        self.assertIsInstance(record.exc_info[1],Rejected)
        self.assertEqual(str(record.exc_info[1]),"mail_unavailable")
