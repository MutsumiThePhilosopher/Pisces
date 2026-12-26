"""Single-slot counters and explicit consent for an optional second egress."""
from dataclasses import asdict,replace
import json
import unittest
from datetime import datetime,timezone
from unittest.mock import patch

from pisces_h01 import limits
from pisces_h01.codec import Rejected,hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant,Backend,MIXED
from pisces_h01.continuity.providers.tariff import catalog, companion, quoted
from sandbox import period_grant as policy,period_pair as pair


def checked_quote_time():
    return datetime.fromisoformat(catalog()["checked_utc"]).replace(tzinfo=timezone.utc)


class DualConsent(unittest.TestCase):
    def setUp(self):
        self.now=1800000000
        self.ctrl=limits.Limits(shared_max_output=10000,shared_timeout=300)
        self.old=dict(guard_digest=hashed(uuid4()),prefix=dict(sha256=hashed(uuid4())),
                         generation=4,remaining_snapshots=40,personal=True,ready=True)
        self.end=self.now+10800
        self.start=dict(schema=policy.LIVE_VERSION,id=uuid4(),guard=self.old["guard_digest"],
              prefix=self.old["prefix"]["sha256"],generation=4,until=self.end,
              requests=180,rounds=36,model=policy.LIVE,max_output=10000,idle=300,reply_parts=3,
              followups=True,initiative_limit=3,coalesce_ms=350,public_reads=4,concurrency=1,
              retention="existing-private-slot",paired_only=True,allow="one-period-with-existing-chatgpt")
        self.first=policy.validate(self.start,self.old,policy.LIVE,self.ctrl,self.now,
                                   policy_installed=True,reads=4)
        self.next=dict(self.old,owner="continuity",generation=5,last_grant=self.first.id,
                       prefix=dict(sha256=hashed(uuid4())))
        self.now+=1250
        self.summary=dict(grant=self.first.id,failures=[],phase="drain",inflight=0,tools=0,
                          mailbox=0,unanswered=0,started=5)
        self.left=self.check()
        self.payload=dict(self.left,previous=self.first.id,study=uuid4(),schema=pair.VERSION,
                          id=uuid4(),guard=self.old["guard_digest"],generation=5,
                          prefix=self.next["prefix"]["sha256"],export=pair.EXPORT,allow=pair.ACTIVATE)

    def check(self,spent=27,initiatives=2,**kw):
        return pair.residual(self.first,dict(self.summary,**kw),spent,initiatives,
                             self.end,self.now+300,self.now,self.ctrl)

    def accept(self,**changes):
        with patch("pisces_h01.continuity.providers.tariff.datetime") as clock:
            clock.now.return_value=checked_quote_time()
            return pair.bind(dict(self.payload,**changes),self.next,self.first,self.left,self.now,live=True)

    def test_fresh_window_preflight_preserves_peak_hold_and_dual_roles(self):
        self.assertIsNone(self.first.profiles[0].target)
        self.first=policy.validate(dict(self.start,schema=policy.WINDOW_VERSION),self.old,
                                   policy.LIVE,self.ctrl,self.now-1250,policy_installed=True,reads=4)
        self.left=self.check()
        self.payload.update(self.left)
        self.assertEqual(self.first.profiles[0].target,524288)
        g=self.accept()
        self.assertEqual(g.calls,153)
        self.assertEqual(g.rounds,31)
        flash=g.backends["deepseek"]
        self.assertEqual(flash.target,g.profiles[0].target)
        self.assertEqual(g.profiles[0].domains,flash.domains)
        self.assertEqual(flash.roles,("monolith",))
        peak=flash.price(flash.max_input,flash.max_output)
        self.assertLessEqual(flash.limit*peak,flash.cost_cap)
        self.assertEqual(flash.limit,min(g.calls,pair.FLASH_MAX,flash.cost_cap//peak))
        self.assertEqual(flash.limit,self.payload["flash_calls"])
        self.assertEqual(flash.cost_cap,pair.FLASH_MICRO)
        self.assertEqual(g,Grant.load(json.loads(json.dumps(asdict(g)))))
        self.assertEqual(len(pair.describe(g)["configured_profiles"]),2)
        with self.assertRaises(Rejected):
            self.accept(flash_calls=flash.limit+1)

    def test_M07_M09_D06_separate_admission_and_shared_remainder(self):
        g=self.accept()
        self.assertEqual((g.calls,g.rounds,g.initiative_limit),(153,31,1))
        self.assertEqual(g.until_ms,self.first.until_ms)
        self.assertEqual(g.duration_ms,g.until_ms-self.now*1000)
        self.assertEqual(g.policy_version,MIXED)
        self.assertEqual(g.max_outstanding,1)
        self.assertEqual(g.web_reads,0)
        self.assertFalse(g.steering or g.auxiliary)
        self.assertEqual(g,Grant.load(json.loads(json.dumps(asdict(g)))))
        b=g.backends["deepseek"]
        self.assertEqual(b.roles,("monolith",))
        self.assertEqual((b.limit,b.cost_cap),(50,10_000_000))
        self.assertLessEqual(b.price(b.max_input,b.max_output)*b.limit,b.cost_cap)
        self.assertEqual(g.choices("deepseek","monolith"),
                         dict(receive=4096,effort="max",inactivity_ms=300000))
        self.assertEqual(g.choices("codex","monolith"),self.first.choices("codex","monolith"))
        self.assertEqual(self.check(169)["flash_calls"],11)
        self.assertEqual(self.check(27,3)["initiatives"],0)
        with self.assertRaises(Rejected):
            g.choices("deepseek","responder")
        for field,value in dict(until=self.end+1,requests=154,rounds=32,initiatives=2,flash_calls=51,
             peak_micro_cny=10000001,export="private",allow=True,previous=uuid4(),guard=hashed(uuid4()),
             generation=4,id=self.first.id,study="..",prefix=self.start["prefix"],auto=True).items():
            with self.subTest(key=field),self.assertRaises(Rejected):
                self.accept(**{field:value})
        for key,kw in dict(budget=dict(spent=180),rounds=dict(started=36),pending=dict(inflight=1),
             failed=dict(failures=["network"]),halt=dict(phase="stop"),bad=dict(initiatives=4),
             tool=dict(tools=1),unheard=dict(unanswered=1)).items():
            with self.subTest(case=key),self.assertRaises(Rejected):
                self.check(**kw)
        self.now=self.end-500
        with self.assertRaises(Rejected):
            self.check()

    def test_M09_D06_unknown_derived_private_and_backend_mismatch(self):
        with self.assertRaises(Rejected):
            Backend("deepseek","deepseek-flash","text",4,policy.PRIVATE)
        with self.assertRaises(Rejected):
            replace(quoted("deepseek-flash","tools",5,cap=10_000_000),domains=("private",))
        with self.assertRaises(Rejected):
            replace(self.first,profiles=self.first.profiles+(companion(180,"private"),))
        g=self.accept()
        b=g.backends["deepseek"]
        with self.assertRaises(Rejected):
            b.allows(("private","unknown"),"monolith")
        for config in (dict(mode="off"),dict(steering=True),dict(web_reads=1),
                       dict(profiles=(g.profiles[0],replace(b,input_price=1))),
                       dict(policy_version="compat.2"),dict(purpose="synthetic")):
            with self.assertRaises(Rejected):
                replace(g,**config)
        with self.assertRaises(Rejected):
            pair.passed(dict(schema="pisces.synthetic.deepseek/1",trial=self.payload["study"],
                synthetic=True,external=False),self.payload["study"],self.now)

    def test_M09_M11_D06_manual_continuation_is_bounded_and_not_recursive(self):
        self.left=self.check(spent=4,initiatives=0,started=1)
        self.payload.update(self.left)
        grant=self.accept()
        prior=dict(self.left,study=self.payload["study"],export=pair.EXPORT,origin=self.end-10800,
                   prior_requests=3,prior_unsubmitted=1,prior_rounds=1,prior_initiatives=0)
        slot=dict(self.next,last_grant=grant.id,generation=6,after=self.now+300)
        rows=[dict(provider="deepseek" if i else "codex",id=uuid4(),withdrawn=i==44,
                   held=163840,charge=0 if i==44 else 1000) for i in range(45)]
        recovery=dict(outer={"ordinal":45},refused=rows[-1]["id"],local_slots=1,
                      schema="pisces.unsubmitted/1")
        frame=dict(summary=dict(self.summary,phase="recovered",grant=grant.id,unanswered=1,started=1),
                   mail=dict(attempts=0),recovery=recovery)
        obj=dict(self.payload,previous=grant.id,generation=6,id=uuid4(),schema=pair.HANDOFF,
                 allow=pair.CONTINUE,requests=131,rounds=34,flash_calls=6)
        def resume(**changes):
            with patch("pisces_h01.continuity.providers.tariff.datetime") as clock:
                clock.now.return_value=checked_quote_time()
                return pair.continuation(grant,dict(carry=prior,end=self.end),frame,rows,slot,
                                         dict(obj,**changes),self.now+100,self.ctrl)
        g,carry=resume()
        self.assertEqual((g.until_ms,g.calls,g.rounds,g.web_reads),(grant.until_ms,131,34,0))
        self.assertEqual(g.backends["deepseek"].limit,6)
        self.assertEqual(carry["prior_hold"],44*163840)
        self.assertEqual(carry["prior_requests"]+carry["prior_unsubmitted"]+g.calls,180)
        self.assertEqual(Grant.load(json.loads(json.dumps(asdict(g)))),g)
        for key,value in dict(until=self.end+1,requests=132,rounds=35,flash_calls=7,initiatives=4,
                              schema=pair.VERSION,id=grant.id,export="all",allow=pair.ACTIVATE).items():
            with self.assertRaises(Rejected):
                resume(**{key:value})
        for d,k,v in [(rows[2],"withdrawn",True),(rows[-1],"withdrawn",False),
                      (frame["mail"],"attempts",1),(prior,"manual",True),
                      (rows[2],"charge",None),(recovery,"outer",None)]:
            with patch.dict(d,{k:v}),self.assertRaises(Rejected):
                resume()

    def test_D06_M11_change_money_once_with_receipts_and_no_new_shared_time(self):
        self.left=self.check(spent=4,initiatives=0,started=1)
        self.payload.update(self.left)
        old=self.accept()
        grant=replace(old,profiles=(replace(old.profiles[0],limit=131),companion(6,"private")),
                      calls=131,rounds=34)
        prior=dict(self.left,study=self.payload["study"],export=pair.EXPORT,origin=self.end-10800,
                   manual=True,requests=131,rounds=34,prior_requests=47,prior_unsubmitted=2,
                   prior_rounds=2,prior_initiatives=0,prior_peak=300000,prior_flash=44)
        slot=dict(self.next,last_grant=grant.id,generation=6,after=self.now+300)
        rows=[dict(provider="deepseek" if i<6 else "codex",id=uuid4(),withdrawn=False,
                   resolved=True,held=163840,charge=5000,sample=dict(state="completed")) for i in range(15)]
        frame=dict(summary=dict(self.summary,phase="drain",grant=grant.id,started=2,ended=2),
                   mail=dict(unknown=False,fault=False))
        obj=dict(self.payload,previous=grant.id,generation=6,id=uuid4(),schema=pair.MONEY,
                 allow=pair.CASH_AUTH,requests=116,rounds=32,paid_micro_cny=330000,
                 material=pair.DISPLAY,target=hashed("isolated"),initiatives=2,max_output=15000)
        del obj["flash_calls"]
        def resume(**changes):
            with patch("pisces_h01.continuity.providers.tariff.datetime") as clock:
                clock.now.return_value=checked_quote_time()
                return pair.monetary(grant,dict(carry=prior,end=self.end),frame,rows,1,slot,
                                         dict(obj,**changes),self.now+900,replace(self.ctrl,shared_max_output=15000),(44,300000))
        g,carry=resume()
        b=g.backends["deepseek"]
        self.assertEqual((g.until_ms,g.calls,g.rounds,g.web_reads),(grant.until_ms,116,32,0))
        self.assertEqual((b.limit,b.cost_cap,g.flash_paid_micro),(116,10_000_000,330000))
        self.assertGreater(b.limit*b.price(b.max_input,b.max_output),b.cost_cap)
        self.assertEqual(carry["prior_requests"]+carry["prior_unsubmitted"]+g.calls,180)
        self.assertEqual(Grant.load(json.loads(json.dumps(asdict(g)))),g)
        self.assertIsNone(pair.describe(g)["flash_calls"])
        self.assertEqual([g.choices(k,r)["receive"] for k,r in
                          [("codex","monolith"),("codex","responder"),("deepseek","monolith")]],
                         [15000,2048,4096])
        with patch.dict(rows[-1]["sample"],state="rejected",out_tok=11636), \
             patch.dict(frame["summary"],phase="recovered",unanswered=1), \
             patch.dict(frame,recovery=dict(schema="pisces.unsubmitted/1",limit=rows[-1]["id"],local_slots=1)):
            bounded,after=resume(requests=115)
            self.assertEqual((after["prior_requests"],after["prior_unsubmitted"],bounded.calls),(62,3,115))
            with self.assertRaises(Rejected):
                resume()
        for key,value in dict(until=self.end+1,requests=117,rounds=33,paid_micro_cny=329999,max_output=15001,
                              peak_micro_cny=11000000,initiatives=3,schema=pair.HANDOFF,flash_calls=2,
                              material="public",target=None,export="all",allow=pair.ACTIVATE).items():
            with self.assertRaises(Rejected):
                resume(**{key:value})
        for d,k,v in [(rows[2],"charge",None),(rows[2],"resolved",False),
                      (frame["mail"],"unknown",True),(prior,"monetary",True),
                      (prior,"prior_peak",299999),(prior,"prior_requests",48)]:
            with patch.dict(d,{k:v}),self.assertRaises(Rejected):
                resume()
        with self.assertRaises(Rejected):
            replace(g,flash_paid_micro=None)
        with self.assertRaises(Rejected):
            replace(g,flash_paid_micro=b.cost_cap-b.price(b.max_input,b.max_output)+1)
        # Old grants retain their original fingerprint exactly.
        original=asdict(grant)
        self.assertIs(original.pop("event_dm"),False)
        self.assertIsNone(original.pop("flash_paid_micro"))
        self.assertIsNone(original.pop("terra_spent"))
        self.assertIs(original["scheduling"].pop("coalition_rank"),False)
        self.assertIs(original["scheduling"].pop("image_cognition"),False)
        self.assertIs(original["scheduling"].pop("image_recall"),True)
        self.assertIs(original["scheduling"].pop("shared_mind"),False)
        self.assertIs(original["scheduling"].pop("unified_agency"),False)
        self.assertIs(original["scheduling"].pop("common_projection"),False)
        # These opt-ins also postdate the original billing wire. Assert each
        # default before comparing the independently reconstructed shape.
        for field in ("measured_routing", "h02_dynamics", "h02_local_only", "listen_when_idle",
                      "self_model", "self_lab", "self_no_feedback", "self_no_broadcast"):
            self.assertIs(original["scheduling"].pop(field),False)
        self.assertEqual(grant.fingerprint,hashed(original))
        self.assertEqual(Grant.load(json.loads(json.dumps(original))),grant)
