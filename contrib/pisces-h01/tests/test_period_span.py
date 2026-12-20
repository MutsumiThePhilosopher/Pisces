"""Cross-block ceilings, stop signals and approval binding. No provider network."""
from dataclasses import asdict,replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pisces_h01 import limits
from pisces_h01.codec import Rejected,hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant,TERRA_TOTAL,TERRA_HOLD,EXTENDED_MICRO
from pisces_h01.continuity.providers.tariff import companion
from sandbox import period_span as span,period_pair as pair
import test_period_pair


class SpanTests(unittest.TestCase):
    def setUp(self):
        f=test_period_pair.DualConsent()
        f.setUp()
        g=f.accept()
        self.g=replace(g,flash_paid_micro=100,receive=15000,
              profiles=(replace(g.profiles[0],max_output=15000),companion(g.calls,g.purpose,money=True)))
        self.c=limits.Limits(shared_max_output=15000,shared_timeout=300)
        self.m=span.Meter(12000,140,1,3,0,1,2)
        self.report=dict(f.next,last_grant=g.id)
        self.now=f.now
        self.target=hashed(uuid4())
        self.prior=dict(carry=dict(export=pair.EXPORT,study=uuid4(),material=pair.DISPLAY,target=self.target))
        self.obj=dict(self.prior["carry"],schema=span.SCHEMA,allow=span.ALLOW,id=uuid4(),previous=g.id,
                    guard=f.next["guard_digest"],generation=f.next["generation"],prefix=f.next["prefix"]["sha256"],
                    until=self.now+43000,max_output=15000,terra_limit=TERRA_TOTAL,
                    peak_micro_cny=EXTENDED_MICRO,**self.m.terms())
    def test_new_capacity_authorization_preserves_shared_meter_and_scope(self):
        from pisces_h01 import meter
        old=self.obj.copy()
        self.assertIsNone(span.requested_window(old))
        for limit in (None,*meter.TARGETS):
            obj=dict(old,schema=span.WINDOW_SCHEMA)
            if limit:
                obj["context"]=dict(schema=meter.VERSION,target_tokens=limit)
            self.assertEqual(span.bind(obj,self.report,(self.g,self.prior),self.m,
                             self.now,self.target),hashed(obj))
            target=span.requested_window(obj)
            self.assertEqual(target,limit or 524288)
            new=span.next_grant(self.g,self.m,uuid4(),self.now,self.now+4000,self.c,
                                live=False,target=target)
            self.assertEqual([p.target for p in new.profiles],[target,target])
            self.assertEqual(new.scheduling.workspace_tokens,target)
            self.assertEqual(new.flash_paid_micro,self.m.flash)
            self.assertEqual(new.terra_spent,self.m.terra)
            self.assertEqual(new.calls,self.c.shared_requests)
            self.assertEqual(new.backends["deepseek"].max_output,self.g.backends["deepseek"].max_output)
            self.assertEqual(new.max_outstanding,1)
            self.assertEqual(new,Grant.load(json.loads(json.dumps(asdict(new)))))
            self.assertTrue(all(p.wire_bytes==meter.INPUT_FRAME for p in new.profiles))
            self.assertTrue(all(not p.verified_window_tokens for p in new.profiles))
        self.assertEqual(old,self.obj)
        for bad in (None,dict(schema=meter.VERSION,target_tokens=524289),
                    dict(schema=meter.VERSION,verified_window_tokens=524288)):
            with self.assertRaises(Rejected):
                span.bind(dict(old,schema=span.WINDOW_SCHEMA,context=bad),
                          self.report,(self.g,self.prior),self.m,self.now,self.target)

    def test_D06_M07_M11_token_price_and_ancestry(self):
        def check(**kw):
            return span.bind(dict(self.obj,**kw),self.report,(self.g,self.prior),self.m,
                             self.now,self.target)
        self.assertEqual(check(),hashed(self.obj))
        for k,v in dict(terra_spent=0,terra_limit=TERRA_TOTAL+1,paid_micro_cny=0,
             peak_micro_cny=EXTENDED_MICRO+1,initiatives=3,until=self.now+span.MAXIMUM+1,
             max_output=10000,study=uuid4(),target=hashed("other"),material=None,
             generation=6,previous=uuid4(),export="any",guard=hashed("other"),prefix=hashed("other"),
             id=self.g.id,requests=180,allow="auto",schema="other").items():
            with self.subTest(key=k),self.assertRaises(Rejected):
                check(**{k:v})
        g=span.next_grant(self.g,self.m,uuid4(),self.now,self.now+10800,self.c,live=False)
        self.assertEqual(Grant.load(json.loads(json.dumps(asdict(g)))),g)
        self.assertEqual((g.terra_spent,g.flash_paid_micro,g.initiative_limit),(12000,140,2))
        self.assertEqual((g.calls,g.rounds,g.web_reads,g.max_outstanding),(180,36,0,1))
        self.assertEqual(g.backends["deepseek"].cost_cap,50000000)
        self.assertEqual(g.choices("codex","monolith")["receive"],15000)
        self.assertEqual(g.choices("codex","responder")["receive"],2048)
        self.assertNotEqual(replace(g,terra_spent=12001).fingerprint,g.fingerprint)
        with self.assertRaises(Rejected):
            replace(g,terra_spent=None)
        with self.assertRaises(Rejected):
            replace(g,flash_paid_micro=None)
        m=replace(self.m,flash=9999999,terra=46464,groups=3)
        two=span.next_grant(g,m,uuid4(),self.now+10700,self.now+12500,self.c,live=False)
        self.assertEqual((two.terra_spent,two.flash_paid_micro,two.initiative_limit),(46464,9999999,0))
        self.assertEqual(two.until_ms,(self.now+12500-limits.COMMIT_SECONDS)*1000)
        for m in (replace(m,flash=50000000),replace(m,terra=TERRA_TOTAL-TERRA_HOLD+1)):
            self.assertFalse(m.room())
            with self.assertRaises(Rejected):
                span.next_grant(g,m,uuid4(),self.now,self.now+10800,self.c,live=False)

    def test_C10_D06_recount_withdrawal_truncation_no_double_count(self):
        a=dict(resolved=True,withdrawn=False,provider="codex",sample=dict(in_tok=220,out_tok=15001,think_tok=9870))
        b=dict(a,provider="deepseek",charge=100,held=200)
        c=dict(resolved=True,withdrawn=True)
        m=self.m.add([a,b,c],1,2,1)
        self.assertEqual(m,span.Meter(27221,240,2,5,2,3,3))
        for r in (dict(b,charge=201),dict(b,charge=None),dict(c,resolved=False),dict(b,provider="other")):
            with self.assertRaises(Rejected):
                self.m.add([r],0,0,0)

    def test_C13_no_restart_after_stop_ambiguity_recovery_or_fault(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            f=dict(summary=dict(failures=[],unanswered=0),mail=dict(fault=False,unknown=False))
            s=dict(ok=True,replay_matches=True,stopped=True,automatic_resume=False,reason="rounds",pending={"action":0})
            def proceed(**kw):
                return span.advance(dict(s,**kw),f,p)
            for reason in ("rounds","time_margin","budget"):
                self.assertTrue(proceed(reason=reason))
            for reason in ("stop","pause","force","recovered","drain","unknown","controller_error","ownership_loss"):
                self.assertFalse(proceed(reason=reason))
            self.assertFalse(proceed(recovered=True))
            self.assertFalse(proceed(pending={"reply":1}))
            f["mail"]["unknown"]=True
            self.assertFalse(proceed())
            f["mail"]["unknown"]=False
            (p/"halt").touch()
            self.assertFalse(proceed())
