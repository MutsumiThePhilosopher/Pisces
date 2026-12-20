"""Offline completed-product and replay checks, with no send route."""
from dataclasses import replace

from continuity_fixture import AsyncCase, Provider, invoke, message
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.first_reply import claim, identify, prepare
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.outer_reply_proof import reserve, simulate
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
import test_managed_direct as base


class FirstReply(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post

    def exercise(self, arm):
        flash=companion(10,"synthetic")
        enabled=[True]
        carry={}
        async def run(j,subject,g,terra):
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start,route=lambda _:((subject,),()))
                self.post("Could you catch me up on the inlet reading?")
                await dm.poll()
            row,=dm.ready()
            known=arm!="unshown"
            requested=subject
            if not known:
                from pisces_h01.continuity.threads import Threads
                requested=Threads(j).open("unrelated, not routed")
            data="NO_REPLY" if arm=="none" else "The east gauge still needs a second measurement."
            if arm.startswith("outer"):
                data+="\n[[next]]\nIt should be ready later today."
            code="continuity reply <<'MESSAGE'\n"+data+"\nMESSAGE"
            provider="deepseek" if arm in ("flash","multiple","outer_unknown","outer_stopped") else "codex"
            candidate=g.providers[provider]
            response=None if provider=="deepseek" else "```bash\n"+code+"\n```"
            tools=() if provider=="codex" else (dict(id="call_reply",name="sandbox_job",value=code),)
            if arm=="multiple":
                tools=(*tools,dict(id="call_other",name="sandbox_job",value="true"))

            async def produce(pkt,a,wire):
                return bound_receipt(pkt,"completed",effective=pkt.envelope["effort"],
                    activity=uuid4(),response=response,tools=tools,
                    usage=dict(in_tok=121,out_tok=58,think_tok=16))
            candidate.respond=produce
            out=await g.submit(invoke(requested,body="Consider the current message.",
                depends=(CONVERSATION,),preferred_backend=provider))
            self.assertTrue(out.usable,out.receipt.reason)
            pkt,_=candidate.calls[-1]
            e=pkt.envelope
            self.assertEqual(len(candidate.calls),1)
            if arm in ("unshown","multiple"):
                with self.assertRaisesRegex(Rejected,"first_reply_ticket" if not known else "literal_first_reply"):
                    prepare(g,e,row["id"],response=response,tools=tools)
                self.assertFalse(j.items("action"))
                return

            product=prepare(g,e,row["id"],response=response,tools=tools)
            if arm=="edited":
                observation=j.get("inbox",row["source"]).data["observation"]
                from pisces_h01.continuity.inbox import Observation
                corrected=Observation("paired.dm",row["segment"],2,j.clock(),"I meant the western inlet.",
                                      "synthetic",phase="edited",effects=(CONVERSATION,),
                                      threads=(subject,dm.thread),refs=tuple(observation["refs"]))
                await g.inbox.receive(corrected)
                with self.assertRaisesRegex(Rejected,"first_reply_offline_scope|first_reply_ticket"):
                    claim(g,e,product)
                self.assertIsNone(j.get("cursor",identify(g,product)))
                return

            if product.parts:
                forged=("A different body.",)
                with self.assertRaisesRegex(Rejected,"first_reply_changed"):
                    claim(g,e,replace(product,parts=forged,digest=hashed(forged)))
                if provider=="deepseek":
                    with self.assertRaisesRegex(Rejected,"first_reply_changed"):
                        claim(g,e,replace(product,call="call_forged"))
            token=claim(g,e,product)
            if arm.startswith("outer"):
                kw=dict(response=response,tools=tools)
                with self.assertRaisesRegex(Rejected,"outer_mismatch"):
                    reserve(g,e,replace(product,call="wrong"),token,**kw)
                lease=reserve(g,e,product,token,**kw)
                with self.assertRaisesRegex(Rejected,"outer_already_reserved"):
                    reserve(g,e,product,token,**kw)
                with self.assertRaisesRegex(Rejected,"outer_changed_part"):
                    simulate(g,e,lease,row["id"],1,"changed","confirmed",**kw)
                if arm=="outer_stopped":
                    enabled[0]=False
                    with self.assertRaisesRegex(Rejected,"outer_offline_scope"):
                        simulate(g,e,lease,row["id"],1,product.parts[0],"confirmed",**kw)
                    self.assertEqual(replay(self.control).get("cursor",lease.id).data["states"],
                                     ["reserved","reserved"])
                else:
                    outcome="confirmed" if arm=="outer_confirmed" else arm.removeprefix("outer_")
                    self.assertEqual(simulate(g,e,lease,row["id"],1,product.parts[0],outcome,**kw),outcome)
                    cold=replay(self.control)
                    self.assertEqual(cold.get("cursor",lease.id).data["states"],[outcome,"reserved"])
                    with self.assertRaisesRegex(Rejected,"outer_already_attempted"):
                        simulate(g,e,lease,row["id"],1,product.parts[0],"confirmed",**kw)
                    if outcome=="unknown":
                        carry.update(e=e,lease=lease,reply=row["id"],parts=product.parts,kw=kw)
                    if outcome=="confirmed":
                        self.assertEqual(simulate(g,e,lease,row["id"],2,product.parts[1],"confirmed",**kw),
                                         "confirmed")
                    else:
                        with self.assertRaisesRegex(Rejected,"outer_unconfirmed_prior"):
                            simulate(g,e,lease,row["id"],2,product.parts[1],"confirmed",**kw)
            proof=j.get("cursor",identify(g,product))
            self.assertEqual(proof.ref,token)
            self.assertEqual(proof.data["state"],"no_reply" if arm=="none" else "proof_only")
            self.assertEqual(proof.data["request"],out.id)
            with self.assertRaisesRegex(Rejected,"first_reply_offline_scope" if arm=="outer_stopped" else "first_reply_claimed"):
                claim(g,e,product)
            self.assertEqual(j.get("reply",row["id"]).data["state"],"queued")
            self.assertFalse(j.items("action") or j.items("part"))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,calls=10,paired_dm=True,policy_version=MIXED,
            scheduling=Scheduling(shared_mind=True,image_cognition=True),extra=(Provider(flash),),
            options=dict(workspace=True),reply_parts=2,guard=lambda:enabled[0])

        if carry:
            async def restarted(j,subject,g,terra):
                self.assertEqual(j.get("cursor",carry["lease"].id).data["states"],
                                 ["unknown","reserved"])
                with self.assertRaisesRegex(Rejected,"outer_offline_scope"):
                    simulate(g,carry["e"],carry["lease"],carry["reply"],1,carry["parts"][0],
                             "confirmed",**carry["kw"])
                with self.assertRaisesRegex(Rejected,"outer_offline_scope"):
                    simulate(g,carry["e"],carry["lease"],carry["reply"],2,carry["parts"][1],
                             "confirmed",**carry["kw"])
            self.drive(restarted,calls=10,paired_dm=True,policy_version=MIXED,
                       scheduling=Scheduling(shared_mind=True,image_cognition=True),
                       options=dict(workspace=True),reply_parts=2,extra=(Provider(flash),))

    def test_terra_single_literal(self): self.exercise("terra")
    def test_flash_single_literal(self): self.exercise("flash")
    def test_multiple_flash_calls_never_claim(self): self.exercise("multiple")
    def test_unshown_other_thread_never_claims(self): self.exercise("unshown")
    def test_edited_message_revokes_claim(self): self.exercise("edited")
    def test_no_reply_proves_decision_without_a_send_path(self): self.exercise("none")

    def test_outer_terra_confirmed_enables_next(self): self.exercise("outer_confirmed")
    def test_outer_flash_unknown_preserved(self): self.exercise("outer_unknown")
    def test_outer_known_not_submitted_distinct(self): self.exercise("outer_not_submitted")
    def test_outer_stopped_before_submit(self): self.exercise("outer_stopped")
