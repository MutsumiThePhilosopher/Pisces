"""A new amount never reopens an old grant or erases the old receipts."""
from dataclasses import asdict,replace
import json
import unittest

from pisces_h01 import meter
from pisces_h01.codec import canonical,hashed,Rejected
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant,FLASH_LONG
from sandbox import period_span as span,period_epoch as epoch
import test_period_span


class Epoch(unittest.TestCase):
    def setUp(self):
        case=test_period_span.SpanTests()
        case.setUp()
        self.c=case
        old=dict(case.obj,wide=True,flash_output=FLASH_LONG)
        self.now=old["until"]+100
        self.pair=hashed(uuid4())
        prior=span.next_grant(case.g,case.m,uuid4(),case.now,case.now+10800,case.c,
                             output=FLASH_LONG,live=False)
        self.template=(prior,dict(carry=dict(case.prior["carry"],span=old["id"],block=1,
                                until=old["until"],authority=hashed(old))))
        self.report=dict(case.report,wide_archive=True,generation=old["generation"]+1,
                         last_grant=prior.id,prefix=dict(sha256=hashed(uuid4())))
        self.book=epoch.Book(old,"drain",case.m,{prior.id:span.Meter()},hashed(uuid4()),
                             None,dict(),hashed(uuid4()))
        ident=uuid4()
        funding=dict(anchor=prior.id,id=ident,issued=self.now-1,receipt=self.book.receipt)
        self.obj=dict(old,schema=epoch.NEW,id=ident,allow=epoch.ALLOW,
                      generation=self.report["generation"],prefix=self.report["prefix"]["sha256"],
                      predecessor_span=old["id"],previous=prior.id,pair=self.pair,
                      context=dict(schema=meter.VERSION,target_tokens=meter.TARGET),
                      funding=funding,until=self.now+28800,**span.Meter().terms())

    def bind(self,**kw):
        return epoch.bind(dict(self.obj,**kw),self.report,self.template,self.book,self.now,
                          self.c.target,self.pair)

    def test_expired_predecessor_requires_new_approval_and_preserves_profile(self):
        digest,spent,inbox=self.bind()
        self.assertEqual((digest,spent,inbox),(hashed(self.obj),span.Meter(),self.now))
        self.assertLessEqual(len(canonical(self.obj).encode()),2048)
        self.assertNotEqual(self.book.total,spent)
        g=span.next_grant(self.template[0],spent,uuid4(),self.now,self.now+10800,
                         self.c.c,output=FLASH_LONG,target=span.requested_window(self.obj),live=False)
        self.assertEqual((g.terra_spent,g.flash_paid_micro,g.initiative_limit),(0,0,3))
        self.assertEqual(g.max_outstanding,1)
        self.assertEqual((g.calls,g.rounds,g.web_reads),(180,36,0))
        self.assertTrue(g.paired_dm and g.native_history)
        self.assertFalse(g.scheduling.image_cognition)
        self.assertEqual(g.backends["deepseek"].cost_cap,50_000_000)
        self.assertEqual(g.backends["deepseek"].max_output,15000)
        self.assertEqual(g.scheduling.workspace_tokens,524288)
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))),g)
        with self.assertRaises(Rejected):
            span.bind(self.obj,self.report,self.template,spent,self.now,self.c.target,
                      ancestor=self.book.prior)
        for k,v in dict(allow="renew",schema=epoch.CONTINUE,terra_spent=1,paid_micro_cny=1,
                initiatives=1,wide=False,until=self.now+span.MAXIMUM+1,previous=uuid4(),
                id=uuid4(),guard=hashed("other"),pair=hashed("other"),
                prefix=hashed("other"),generation=1,predecessor_span=uuid4(),
                flash_output=4096,context=None,extra="no",target=hashed("other"),
                peak_micro_cny=50_000_001,terra_limit=100_000_001).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                self.bind(**{k:v})
        for k,v in (("anchor",uuid4()),("receipt",hashed("other")),("issued",self.now+1),
                    ("issued",self.book.prior["until"]-1),("id",uuid4()),("auto",True)):
            with self.subTest(field=k),self.assertRaises(Rejected):
                self.bind(funding=dict(self.obj["funding"],**{k:v}))
        for k,v in dict(ready=False,remaining_snapshots=0,personal=False,owner="compat",
                        queue_review={"bad":True},fault_review={"bad":True}).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                epoch.bind(self.obj,dict(self.report,**{k:v}),self.template,self.book,self.now,
                           self.c.target,self.pair)

    def test_owl_requires_named_explicit_authority_and_retains_pair_limits(self):
        digest,spent,_=self.bind(owl=epoch.OWL)
        self.assertNotEqual(digest,self.bind()[0])
        self.assertLessEqual(len(canonical(dict(self.obj,owl=epoch.OWL)).encode()),2048)
        def grant(value,target=meter.TARGET):
            return span.next_grant(self.template[0],spent,uuid4(),self.now,self.now+10800,
                              self.c.c,output=FLASH_LONG,target=target,live=False,owl=value)
        plain,active=grant(None),grant(epoch.OWL)
        self.assertTrue(active.managed_image)
        self.assertEqual(Grant.load(json.loads(canonical(asdict(active)))),active)
        self.assertEqual(plain,replace(active,id=plain.id,
            scheduling=replace(active.scheduling,image_cognition=False)))
        for forged in (False,True,None,"enabled","all",""):
            with self.subTest(forged=forged),self.assertRaises(Rejected):
                self.bind(owl=forged)
        with self.assertRaises(Rejected):
            grant(epoch.OWL,None)
        with self.assertRaises(Rejected):
            self.bind(owl=epoch.OWL,context=dict(self.obj["context"],target_tokens=65536))

    def test_verbatim_device_requires_new_explicit_terms_same_owner_and_no_inferred_upgrade(self):
        from sandbox.period_pair import DISPLAY,ORIGINAL
        stamp,spent,_=self.bind(owl=epoch.OWL,material=ORIGINAL)
        self.assertNotEqual(stamp,self.bind(owl=epoch.OWL)[0])
        plain=dict(self.obj,owl=epoch.OWL)
        obj=dict(plain,material=ORIGINAL)
        self.assertEqual(plain["material"],DISPLAY)
        grant=span.next_grant(self.template[0],spent,uuid4(),self.now,self.now+10800,
                              self.c.c,output=FLASH_LONG,target=meter.TARGET,live=False,owl=epoch.OWL)
        carry={k:obj[k] for k in ("owl","target","material")}
        epoch.check_agency(obj,carry,grant)
        for changes in (dict(material="enabled"),dict(material=ORIGINAL,owl=None),
                        dict(material=ORIGINAL,target=hashed(uuid4()))):
            with self.subTest(changes=changes),self.assertRaises(Rejected):
                self.bind(**({"owl":epoch.OWL} | changes))
        with self.assertRaises(Rejected):
            self.bind(material=ORIGINAL)
        follow=dict(obj,schema=epoch.CONTINUE,allow=epoch.FOLLOW)
        self.assertTrue(epoch.same_scope(follow,obj))
        self.assertFalse(epoch.same_scope(follow,plain))
        for wrong in (dict(carry,target=hashed(uuid4())),dict(carry,material=DISPLAY),
                      dict(carry,owl=None)):
            with self.assertRaises(Rejected):
                epoch.check_agency(obj,wrong,grant)
        with self.assertRaises(Rejected):
            epoch.check_agency(plain,carry,grant)

    def test_unified_needs_explicit_authority(self):
        _,spent,_=self.bind(owl=epoch.OWL,agency=epoch.UNIFIED)
        for values in (dict(agency=epoch.UNIFIED),dict(owl=epoch.OWL,agency=True),
                       dict(owl=epoch.OWL,agency=None)):
            with self.assertRaises(Rejected):
                self.bind(**values)
        old=dict(self.obj,owl=epoch.OWL)
        self.assertFalse(epoch.same_scope(dict(old,schema=epoch.CONTINUE,agency=epoch.UNIFIED),old))
        g=span.next_grant(self.template[0],spent,uuid4(),self.now,self.now+10800,self.c.c,
            output=FLASH_LONG,target=meter.TARGET,live=False,owl=epoch.OWL,agency=epoch.UNIFIED)
        self.assertTrue(g.scheduling.unified_agency and g.scheduling.shared_mind)
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))),g)
        self.assertNotEqual(g.fingerprint,replace(g,scheduling=replace(g.scheduling,
            unified_agency=False)).fingerprint)

    def test_ordinary_events_require_matching_explicit_terms_and_no_legacy_upgrade(self):
        stated = dict(owl=epoch.OWL, agency=epoch.EVENTS)
        digest, spent, _ = self.bind(**stated)
        terms = dict(self.obj, **stated)
        self.assertEqual(digest, hashed(terms))
        self.assertLessEqual(len(canonical(terms).encode()), 2048)
        prior = dict(self.obj, owl=epoch.OWL)
        self.assertFalse(epoch.same_scope(dict(terms, schema=epoch.CONTINUE), prior))
        self.assertFalse(epoch.same_scope(dict(prior, schema=epoch.CONTINUE), terms))
        with self.assertRaises(Rejected):
            self.bind(agency=epoch.EVENTS)
        args = (self.template[0], spent, uuid4(), self.now, self.now+10800, self.c.c)
        opts = dict(output=FLASH_LONG, target=meter.TARGET, live=False)
        active = span.next_grant(*args, **opts, **stated)
        old = span.next_grant(*args, **opts, owl=epoch.OWL)
        self.assertTrue(active.event_dm and active.paired_dm)
        self.assertFalse(active.scheduling.unified_agency or active.coalesce_ms or active.followups)
        from sandbox import period_pair
        self.assertEqual(list(period_pair.describe(active)["roles"]), ["monolith"])
        self.assertTrue({"responder", "notes"}.isdisjoint(active.enabled_roles("codex")))
        self.assertIn("responder", old.enabled_roles("codex"))
        self.assertEqual(active.scheduling.policy(), old.scheduling.policy())
        self.assertEqual(Grant.load(json.loads(canonical(asdict(active)))), active)
        self.assertNotEqual(active.fingerprint, old.fingerprint)
        epoch.check_agency(terms, stated, active)
        for signed, carried, grant in ((prior, stated, active), (terms, {}, active),
                                        (terms, stated, old), (prior, {}, active),
                                        (terms, dict(stated, agency=epoch.UNIFIED), active)):
            with self.assertRaises(Rejected):
                epoch.check_agency(signed, carried, grant)

    def test_checked_terra_subwindow_keeps_owl_and_flash_scope(self):
        context=dict(self.obj["context"],terra_verified_tokens=262144)
        self.bind(context=context,owl=epoch.OWL)
        self.assertLessEqual(len(canonical(dict(self.obj,owl=epoch.OWL,context=context)).encode()),2048)
        obj=dict(self.obj,context=context,owl=epoch.OWL)
        target=span.requested_window(obj)
        limit=span.terra_bound(obj)
        g=span.next_grant(self.template[0],span.Meter(),uuid4(),self.now,self.now+10800,
              self.c.c,output=FLASH_LONG,target=target,live=False,owl=epoch.OWL,terra_verified=limit)
        self.assertTrue(g.managed_image)
        self.assertEqual((target,limit),(524288,262144))
        for role in ("responder","monolith","notes","recap"):
            terra=g.backends["codex"]
            self.assertEqual(terra.measure(100,1,g.choices("codex",role)["receive"])["effective_tokens"],limit)
        self.assertFalse(terra.measure(262144,1,15000)["fits"])
        self.assertTrue(g.backends["deepseek"].measure(262144,1,15000)["fits"])
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))),g)
        for change in (dict(terra_verified_tokens=-1),dict(terra_verified_tokens=True),
                       dict(terra_verified_tokens=None),dict(terra_verified_tokens=262145),
                       dict(terra_verified_tokens=524288,target_tokens=262144),dict(flash_verified_tokens=262144)):
            with self.subTest(change=change),self.assertRaises(Rejected):
                self.bind(context=dict(context,**change),owl=epoch.OWL)
        with self.assertRaises(Rejected):
            span.requested_window(dict(obj,schema=span.WINDOW_SCHEMA))

    def test_separate_exact_decimal_terra_target(self):
        self.assertEqual(meter.TERRA_TARGET,400000)
        for tokens in (400000,470000):
            self.decimal(tokens)

    def decimal(self,tokens):
        obj=dict(self.obj,context=dict(self.obj["context"],terra_target_tokens=tokens),owl=epoch.OWL)
        self.bind(context=obj["context"],owl=epoch.OWL)
        self.assertLessEqual(len(canonical(obj).encode()),2048)
        g=span.next_grant(self.template[0],span.Meter(),uuid4(),self.now,self.now+10800,
              self.c.c,output=FLASH_LONG,target=span.requested_window(obj),live=False,
              owl=epoch.OWL,terra_target_tokens=span.terra_target(obj))
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))),g)
        self.assertTrue(g.managed_image)
        for p,v in zip(g.profiles,[tokens,524288],strict=True):
            self.assertEqual(p.target,v)
            self.assertIsNone(p.verified_window_tokens)
            self.assertEqual(p.measure(0,1,15000)["effective_tokens"],v)
        for v in (400*1024,400,400000.0,400001,470*1024,470,470000.0,470001,0,True,None,524288):
            with self.subTest(tokens=v),self.assertRaises(Rejected):
                self.bind(context=dict(obj["context"],terra_target_tokens=v),owl=epoch.OWL)
        with self.assertRaises(Rejected):
            self.bind(context=dict(obj["context"],terra_verified_tokens=524288),owl=epoch.OWL)
        with self.assertRaises(Rejected):
            replace(g.profiles[1],context_target_tokens=tokens,max_input=tokens)

    def test_maintenance_neither_refunds_use_nor_extends_clock(self):
        old=self.obj
        spent=span.Meter(90000,12345,2,4,1,2,3)
        g=span.next_grant(self.template[0],span.Meter(),uuid4(),self.now,self.now+10800,
                         self.c.c,output=FLASH_LONG,target=meter.TARGET,live=False)
        self.template=(g,dict(carry=dict(self.c.prior["carry"],span=old["id"],block=1,
                            authority=hashed(old),until=old["until"])))
        self.book=replace(self.book,prior=old,end="drain",inbox=self.now,
                          checkpoints={old["previous"]:spent,g.id:span.Meter()})
        self.report.update(generation=old["generation"]+1,last_grant=g.id)
        self.obj=dict(old,schema=epoch.CONTINUE,id=uuid4(),allow=epoch.FOLLOW,previous=g.id,
                      predecessor_span=old["id"],generation=self.report["generation"],**spent.terms())
        self.now+=3600
        self.assertEqual(self.bind(),(hashed(self.obj),spent,self.now-3600))
        with self.assertRaises(Rejected):
            self.bind(owl=epoch.OWL)
        for k,v in dict(terra_spent=0,paid_micro_cny=0,initiatives=3,until=old["until"]+1,
                        allow=epoch.ALLOW,study=uuid4(),context=dict(schema=meter.VERSION),
                        funding=dict(old["funding"],anchor=g.id)).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                self.bind(**{k:v})
        self.book=replace(self.book,end="budget")
        with self.assertRaises(Rejected):
            self.bind()

    def test_old_amounts_bind_receipt_and_all_previous_generations(self):
        m=self.c.m
        current=m.add([dict(resolved=True,withdrawn=False,provider="codex",
                            sample=dict(in_tok=900,out_tok=300))],1,1,0)
        self.assertEqual(epoch.before(current,m),span.Meter(1200,0,1,1,0,1,0))
        with self.assertRaises(Rejected):
            epoch.before(m,current)
        args=(self.obj["previous"],self.template[1]["carry"],
              dict(generation=7,digest=hashed("closed"),epoch=uuid4()),dict(stopped=True))
        self.assertNotEqual(epoch.receipt(*args,current),epoch.receipt(*args,m))
        for k in asdict(m):
            delta=replace(m,**{k:getattr(m,k)+1})
            self.assertNotEqual(epoch.receipt(*args,delta),epoch.receipt(*args,m))
