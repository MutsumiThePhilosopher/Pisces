"""Join a closed, previously reviewed synthetic notes window to inbox-only work."""
from dataclasses import asdict,replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_idle_recap as fixture
import test_period_notes as prior
from monitor import readout
from pisces_h01.codec import Rejected,canonical,hashed,key
from pisces_h01.continuity import ledger,restart_review as review
from pisces_h01.continuity.journal import Record,uuid4
from pisces_h01.continuity.policy import Grant,TERRA_HOLD,OWL
from sandbox import managed_period as owner,period_controller,period_epoch as epoch
from sandbox import period_read_resume as web
from sandbox import period_restart as restart,period_resume as resume,period_span as span


class JoinedPeriod(unittest.TestCase):
    def setUp(self):
        baseline=prior.ReviewedNotes()
        baseline.setUp()
        self.addCleanup(baseline.doCleanups)
        self.root,self.c,self.parent=baseline.root,baseline.c,baseline.obj
        c,parent,g=self.c,self.parent,baseline.next
        c.now+=250
        carry=dict(c.template[1]["carry"],span=parent["id"],authority=hashed(parent),
                   study=parent["study"],inbox_start=web.INBOX,isolated_tokens=5*TERRA_HOLD)
        c.template=(g,{"carry":carry})
        self.spent=replace(baseline.spent,terra=g.terra_spent+TERRA_HOLD,
                           flash=g.flash_paid_micro+4001,submitted=baseline.spent.submitted+53,
                           unsubmitted=baseline.spent.unsubmitted+1)
        c.book=replace(c.book,prior=parent,end=resume.PHASE,isolated_tokens=5*TERRA_HOLD,
                       checkpoints={parent["funding"]["anchor"]: self.spent,g.id: span.Meter()})
        common=dict(epoch=35,grant=g.id)
        last=self.last=fixture.held({"synthetic":"no_answer"})
        last.update(common,role="responder",thread=uuid4(),state="unknown",
                    reserved_at=1,presented=2,ended_at=3,wire_hash=hashed("wire"))
        last.pop("quarantine")
        rec=last["receipt"]
        rec.update(common,reason="provider_internal_retry",retries=1)
        good=[dict(common,request=uuid4(),role="monolith",provider="deepseek",
                   state="completed",accounting="known",presented=1,receipt=dict(calls=1,n=i,
                   remote_end=True,harness_end=True,usage={"out_tok":10})) for i in range(53)]
        good[46].update(state="rejected")
        good[46]["receipt"]["reason"]="empty_response"
        good[52].update(state="rejected",accounting="withdrawn",presented=None,
                        receipt={"calls":0,"reason":"changed_before_send"})
        units=self.units=good+[last]
        self.jobs=[dict(common,request=u["request"],role="monolith",state="finished",result="ok",rc=0)
                   for u in good if u["state"]=="completed"][:49]
        self.replies=[dict(common,id=uuid4(),source=uuid4(),state="dropped",reason="superseded"),
                      dict(common,id=uuid4(),source=uuid4(),state="failed",reason="no_completion",
                           unit=last["request"],lease=uuid4(),ended=4)]
        last["manifest"]["shown"]=[r["source"] for r in self.replies]
        things=dict(unit=units,action=self.jobs,reply=self.replies,service=[dict(state="closed",owner=35)])
        self.items={k:{(d["request"] if k=="unit" else uuid4()):Record(1,uuid4(),(),d)
                       for d in v} for k,v in things.items()}
        self.view=SimpleNamespace(grant=g.id,epoch=35,items=lambda k:self.items.get(k,{}))
        confirmed=period_controller.posts(self.view)
        state=hashed("synthetic research prefix")
        proof=self.proof=resume.evidence(77,state,g.id,35,last["request"],hashed(rec),
                                         confirmed,0,responder=True)
        approval=replace(review.JOIN,parent=hashed(parent),closed=c.now-150,authorized=c.now-1,
                         until=parent["until"],proof=hashed(proof),receipt=hashed(rec),
                         anchor=hashed([77,state,g.id,35,hashed(rec)]))
        self.enterContext(patch.object(review,"JOIN",approval))
        self.enterContext(patch.object(resume,"JOIN_TERRA",self.spent.terra))
        self.enterContext(patch.object(resume,"JOIN_PAID",self.spent.flash))
        c.report.update(epoch=35,generation=77,last_grant=g.id,terminal_review=proof,
                        prefix=dict(sha256=resume.JOIN_PREFIX,bytes=983),continuity_digest=state,
                        confirmed_hash=confirmed,pending=resume.PENDING.copy(),
                        proofs=[hashed(u["receipt"]) for u in units],isolate=hashed(proof))
        with patch.object(restart,"studies",side_effect=AssertionError("study charged twice")):
            self.obj=c.obj=restart.terms(c.report,c.book,c.now)
        self.next=span.next_grant(g,self.spent,key("span-block",c.obj["id"],0,state),
                     c.now,min(c.now+3600,c.obj["until"]),c.c.c,live=False,owl=OWL,
                     target=span.requested_window(c.obj),terra_verified=span.terra_bound(c.obj),
                     output=c.obj["flash_output"],terra_target_tokens=span.terra_target(c.obj),
                     agency=c.obj["agency"],unlimited=True)

    def test_roundtrip_staging_and_binding(self):
        g,c=self.next,self.c
        self.assertTrue(g.research_inbox and g.event_dm and g.native_history and g.managed_image)
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))),g)
        self.assertFalse(g.followups or g.coalesce_ms or g.scheduling.unified_agency)
        self.assertTrue(g.scheduling.h02_dynamics and g.scheduling.common_projection
                        and g.scheduling.measured_routing and g.scheduling.shared_mind)
        self.assertEqual(resume.finding(self.view,c.report),self.proof)
        self.assertEqual(c.bind()[1],self.spent)
        self.assertEqual(resume.stage(self.view,c.report,g),self.proof)
        self.assertTrue(ledger.quarantined(dict(self.last,state="quarantined",quarantine=self.proof)))
        self.assertEqual(g.rest_ms,0)
        self.assertEqual(g.web_reads,g.initiative_limit)
        self.assertEqual(g.initiative_limit,"unlimited")
        for role in ("responder","notes"):
            with self.assertRaises(Rejected):
                g.choices("codex",role)

    def test_refuse_new_recipient_expiry_discount_mode_or_wrong_parent(self):
        c,g=self.c,self.next
        for changes in (dict(agency=epoch.EVENTS),dict(agency=epoch.UNIFIED),dict(agency=None),
                        dict(prefix=hashed("wrong")),dict(until=c.obj["until"]+1),
                        dict(terra_spent=self.spent.terra-1),dict(paid_micro_cny=self.spent.flash-1),
                        dict(study=uuid4()),dict(pair=hashed("other")),dict(allow=review.NOTES_ALLOW),
                        dict(generation=76),dict(previous=uuid4())):
            with self.subTest(changes=changes),self.assertRaises(Rejected):
                c.bind(**changes)
        with self.assertRaises(Rejected):
            resume.stage(self.view,c.report,replace(g,scheduling=c.template[0].scheduling))
        for field in ("shared_mind","h02_dynamics","measured_routing","common_projection","exploration"):
            with self.subTest(field=field),self.assertRaises(Rejected):
                replace(g,scheduling=replace(g.scheduling,**{field:False}))
        with self.assertRaises(Rejected):
            restart.terms(c.report,replace(c.book,isolated_tokens=4*TERRA_HOLD),c.now)
        for when in (review.JOIN.authorized-1,review.JOIN.until-span.MINIMUM+1):
            with self.assertRaises(Rejected):
                restart.terms(c.report,c.book,when)

    def test_exact_history_and_never_repeat(self):
        for row,field,new in ((self.jobs[0],"rc",1),(self.jobs[1],"partial",True),
                (self.jobs[2],"request",self.last["request"]),(self.jobs[3],"pending",True),
                (self.replies[0],"lease",uuid4()),(self.replies[1],"out",uuid4()),
                (self.replies[1],"unit",uuid4()),(self.replies[1],"state","sent"),
                (self.last["manifest"],"shown",[]),(self.units[52],"presented",2),
                (self.units[15],"accounting","unknown"),(self.c.report,"epoch",34),
                (self.c.report,"confirmed_hash",hashed("sent"))):
            with self.subTest(field=field),patch.dict(row,{field:new}):
                self.assertIsNone(resume.finding(self.view,self.c.report))
        self.assertEqual(resume.finding(self.view,self.c.report),self.proof)

    def test_observer_preserves_all_six_holds_and_inbox(self):
        c,o=self.c,self.obj
        folder=self.root/("span-"+self.parent["id"])
        folder.mkdir(mode=0o700)
        owner.save(folder,"authority",{"terms":self.parent,"stamp":hashed(self.parent)})
        auth=dict(terms=o,stamp=hashed(o),started=c.now,terminal=self.proof)
        old=c.template[1]
        for i in (1,2):
            carry=dict(old["carry"],span=o["id"],authority=auth["stamp"],block=i,
                       study=o["study"],until=web.UNTIL,inbox_start=web.INBOX,
                       isolated_tokens=6*TERRA_HOLD,agency=epoch.JOINED)
            info=dict(carry=carry,start=c.now+i)
            seal=dict(ok=False,reason=resume.PHASE) if i==1 else dict(ok=True,reason="rounds")
            args=(self.root/"current",auth,info,self.next,old,seal)
            self.assertFalse(readout.funded_boundary(*args))
            for changes in (dict(study_debit=1),dict(inbox_start=c.now),dict(isolated_tokens=5*TERRA_HOLD)):
                with patch.dict(carry,changes),self.assertRaises(Rejected):
                    readout.funded_boundary(*args)
