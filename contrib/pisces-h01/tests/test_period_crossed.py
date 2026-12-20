"""A real grant ledger with a metered DS result, a cancelled note and no send lease."""
from dataclasses import replace
import unittest

import test_readout_epoch
from monitor import readout
from pisces_h01.codec import canonical,hashed,Rejected
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as store,period_crossed as crossed,period_epoch as epoch
from sandbox import period_span as span,period_status


class CrossedReceipt(unittest.TestCase):
    def setUp(self):
        m=test_readout_epoch.FundedDisplay()
        m.setUp()
        self.addCleanup(m.doCleanups)
        self.m=m
        path,_,g=m.first
        info=store.read(path/'grant')
        generation=info["previous"]+1
        mark=hashed(uuid4())
        self.now=now=m.now+1200
        calls=[]
        for i,(provider,role) in enumerate((("codex","responder"),("deepseek","monolith"),
                                             ("codex","notes")),1):
            backend=g.backends[provider]
            args=dict(grant=g.id,request=uuid4(),provider=provider,model=backend.model,epoch=generation)
            cap=g.choices(provider,role)["receive"]
            store.save(path,"reservation-%03d"%i,dict(args,ordinal=i,role=role,effort="max",
                policy=g.fingerprint,inactivity_ms=300000,receive=cap,held=backend.price(backend.max_input,cap)))
            r=dict(args,state="completed",remote_end=True,harness_end=True,retries=0,
                   calls=1 if provider=="deepseek" else None,usage=dict(in_tok=1500,out_tok=200,cached=10))
            if role=="notes":
                r.update(state="rejected",reason="changed_before_send",calls=0,usage=None,activity_hash=None)
            if role=="monolith":
                r.update(protocol=dict(tail="tool_calls",counts=dict(calls=1)))
            store.save(path,"receipt-%03d"%i,r)
            calls.append(r)
        ident=uuid4()
        mail=dict(attempts=1,sent=1,simulated=0,received=2,unknown=False,fault=False,
                  proof=hashed({ident:"delivered"}))
        store.save(path,"mail-attempt-"+ident,dict(key=ident,grant=g.id,purpose="reply",
                    request=calls[0]["request"],index=1))
        store.save(path,"mail-receipt-"+ident,dict(key=ident,grant=g.id,status="delivered"))
        status=dict(epoch=generation,grant=g.id,phase="segment_failed",failures=["failed"],
                    started=1,ended=1,role=None,unanswered=0,mailbox=0,tools=0,queued=0,inflight=0,computing=False)
        frame=dict(root=info["root"],grant=g.id,digest=mark,epoch=generation,
                   proof=[hashed(r) for r in calls],summary=status,mail=mail,
                   report=dict(used=len(calls),pending=0),confirmed_hash=hashed({ident:"sent"}))
        store.save(path,"drained",frame)
        prefix=dict(sha256=hashed(uuid4()))
        seal=dict(ok=False,stopped=True,replay_matches=True,automatic_resume=False,generation=generation,
                  digest=mark,pending={},mail=mail,reason="segment_failed",failures=["failed"],
                  compatibility=dict(prefix=prefix),root=info["root"],epoch=generation)
        store.save(path,"sealed",seal)
        store.save(m.base/("span-"+m.obj["id"]),"closed",dict(ok=False,stopped=True,
                   automatic_resume=False,reason="segment_failed",blocks=1,until=m.obj["until"],ended=now-1))
        self.proof=dict(schema=crossed.PROOF,grant=g.id,state=mark,epoch=generation,
                        request=calls[1]["request"],receipt=hashed(calls[1]),withdrawn=calls[2]["request"],
                        incoming=uuid4(),ticket=hashed(uuid4()),evidence=hashed(uuid4()))
        self.report=dict(m.case.report,previous=g.id,generation=generation,prefix=prefix,last_grant=g.id,
                         continuity_digest=mark,epoch=generation,crossed_review=self.proof)
        self.g,self.args=g,(path,info,frame,seal)
        self.spent=span.Meter().add(list(period_status.usage_rows(path,g)),0,1,0)
        self.proposal=dict(m.obj,schema=epoch.CONTINUE,allow=crossed.ALLOW,id=uuid4(),
                         generation=generation,previous=g.id,prefix=prefix["sha256"],
                         predecessor_span=m.obj["id"],reviewed=hashed(self.proof),**self.spent.terms())

    def test_review_is_one_time_and_budget_cannot_reset(self):
        m=self.m
        p=self.proposal
        report=self.report
        path,info,frame,seal=self.args
        self.assertEqual(canonical(store.receipts(path)),canonical((info,frame)))
        self.assertEqual((self.spent.terra,self.spent.submitted,self.spent.unsubmitted),(1700,2,1))
        self.assertGreater(self.spent.flash,0)
        self.assertTrue(crossed.verify(*self.args,self.proof))
        self.assertEqual(epoch.closed(m.base,report,self.now),(m.obj,info["carry"],"segment_failed"))
        self.assertLessEqual(len(canonical(p).encode()),2048)
        book=replace(m.case.book,prior=m.obj,inbox=m.now,end="segment_failed",
                     checkpoints={m.obj["previous"]:self.spent})
        def bind(obj):
            return epoch.bind(obj,report,(self.g,info),book,self.now,m.case.c.target,m.case.pair)
        self.assertEqual(bind(p),(hashed(p),self.spent,m.now))
        for k,v in dict(reviewed=hashed("wrong"),allow=epoch.FOLLOW,terra_spent=0,paid_micro_cny=0,
                        until=p["until"]+1,pair=hashed("other"),funding=dict(p["funding"],id=uuid4())).items():
            with self.subTest(key=k),self.assertRaises(Rejected):
                bind(dict(p,**{k:v}))
        for k,v in dict(state=hashed("other"),grant=uuid4(),epoch=99,request=uuid4(),withdrawn=uuid4(),
                        receipt=hashed("other"),schema="other").items():
            with self.subTest(proof=k),self.assertRaises(Rejected):
                crossed.verify(*self.args,dict(self.proof,**{k:v}))
        for key in ("unknown","fault"):
            with self.assertRaises(Rejected):
                crossed.verify(path,info,dict(frame,mail=dict(frame["mail"],**{key:True})),seal,self.proof)
        for key in ("inflight","queued","tools","mailbox","computing"):
            with self.assertRaises(Rejected):
                crossed.verify(path,info,dict(frame,summary=dict(frame["summary"],**{key:1})),seal,self.proof)
        self.assertFalse(store.read(path/"sealed")["ok"])

    def test_only_attested_child_can_inherit_display_history(self):
        m=self.m
        path,info,frame,seal=self.args
        p=self.proposal
        g=span.next_grant(self.g,self.spent,uuid4(),self.now,self.now+10800,m.case.c.c,live=False,
                  target=524288,terra_target_tokens=400000,output=15000,owl=epoch.OWL)
        successor=m.save(g,p,self.now,m.now,1,self.g.id,seal["digest"])
        auth=m.base/("span-"+p["id"])/"authority"
        with self.assertRaises(Rejected):
            list(readout.prior_periods(successor))
        # Complete only the temporary fixture before verifying the link.
        data=store.read(auth)
        auth.write_text(canonical(dict(data,crossing=self.proof)))
        self.assertTrue(crossed.linked(*self.args,successor[1]))
        self.assertEqual([x[0][0] for x in readout.prior_periods(successor)],[path])
        view=dict(active=True,reserved=0,rows=[])
        readout.call_view(view,successor)
        self.assertNotIn("call_incomplete",view)
        previous,=view["history"]
        self.assertEqual(previous["calls"][-2]["incident"],"superseded_tool")
        self.assertEqual(previous["calls"][-1]["state"],"not_submitted")
        self.assertNotIn("incident",previous["calls"][-1])

    def test_no_claim_no_outbound_no_reuse(self):
        ident=uuid4()
        row=dict(id=ident,ticket=dict(instance=ident),reason="no_completion",state="failed",lease=None)
        self.assertTrue(crossed.missed(row))
        for k,v in dict(lease=uuid4(),claimed=1,unit=uuid4(),out=uuid4(),prior_job=uuid4(),
                        state="sent",reason="no_reply",ticket=dict(instance=uuid4())).items():
            self.assertFalse(crossed.missed(dict(row,**{k:v})))
