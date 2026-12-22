"""Rehearse a receipted conversation followed by one empty, unmetered notes call."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_idle_recap as fixture
import test_period_read_resume as prior
from monitor import readout
from pisces_h01.codec import Rejected, hashed, key
from pisces_h01.continuity import ledger, restart_review as review
from pisces_h01.continuity.journal import Record, uuid4
from pisces_h01.continuity.policy import TERRA_HOLD
from sandbox import managed_period as owner, period_controller
from sandbox import period_read_resume as web, period_refresh as refresh
from sandbox import period_restart as restart, period_resume as resume, period_span as span
from sandbox import period_terminal as terminal


class ReviewedNotes(unittest.TestCase):
    def setUp(self):
        baseline = prior.ReviewedRead()
        baseline.setUp()
        self.addCleanup(baseline.doCleanups)
        self.root, self.c, self.parent = baseline.root, baseline.c, baseline.obj
        c, parent, g = self.c, self.parent, baseline.next
        c.now += 350
        carry = dict(c.template[1]["carry"], span=parent["id"], authority=hashed(parent),
                     study=parent["study"], inbox_start=web.INBOX)
        carry.pop("study_debit", None)
        c.template = (g, {"carry": carry})
        self.spent = replace(baseline.paid, terra=g.terra_spent + TERRA_HOLD + 3200,
                             flash=g.flash_paid_micro + 3041, submitted=baseline.paid.submitted + 31)
        c.book = replace(c.book, prior=parent, end=resume.PHASE, isolated_tokens=4*TERRA_HOLD,
                         checkpoints={parent["funding"]["anchor"]: self.spent, g.id: span.Meter()})
        common = dict(epoch=34, grant=g.id)
        answer = dict(common, request=uuid4(), role="responder", thread=uuid4(), provider="codex",
                      state="completed", accounting="known", receipt={"calls": 1})
        last = self.last = fixture.held({"synthetic": "notes"})
        last.update(common, role="notes", thread=answer["thread"], state="unknown",
                    reserved_at=1, presented=2, ended_at=3, wire_hash=hashed("wire"))
        last.pop("quarantine")
        rec = last["receipt"]
        rec.update(common, reason="provider_internal_retry", retries=1)
        good = [dict(common, request=uuid4(), role="monolith", provider="deepseek",
                     state="completed", accounting="known", receipt=dict(calls=1, n=i))
                for i in range(30)]
        good[3].update(state="rejected", accounting="withdrawn", receipt={"calls": 0})
        units = self.units = good + [answer, last]
        self.jobs = [dict(common, request=u["request"], role="monolith", state="finished", result="ok")
                     for u in good if u["accounting"] == "known"]
        for i in range(3):
            self.jobs[i].update(state="failed")
            self.jobs[i+3].update(state="cancelled")
        self.reply = dict(common, id=uuid4(), state="sent", unit=answer["request"], out=uuid4(), notice=uuid4())
        self.parts = [dict(common, id=uuid4(), index=1, total=1, purpose="share", state="skipped",
                           reason="tool_expired"),
                      dict(common, id=uuid4(), index=1, total=1, purpose="share", state="sent",
                           out=uuid4(), notice=uuid4())]
        things = dict(unit=units, action=self.jobs, reply=[self.reply], part=self.parts,
                      service=[dict(state="closed", owner=34)])
        self.items = {k: {(d["request"] if k == "unit" else uuid4()): Record(1,uuid4(),(),d)
                          for d in v} for k, v in things.items()}
        self.view = SimpleNamespace(grant=g.id, epoch=34, items=lambda k: self.items.get(k, {}))
        confirmed = period_controller.posts(self.view)
        state = hashed("synthetic-prefix")
        proof = self.proof = resume.evidence(76, state, g.id, 34, last["request"], hashed(rec),
                                             confirmed, 2, notes=True)
        approval = replace(review.NOTES, parent=hashed(parent), closed=c.now-150, authorized=c.now-1,
                           until=parent["until"], proof=hashed(proof), receipt=hashed(rec),
                           anchor=hashed([76,state,g.id,34,hashed(rec)]))
        self.enterContext(patch.object(review, "NOTES", approval))
        self.enterContext(patch.object(resume, "NOTES_TERRA", self.spent.terra))
        self.enterContext(patch.object(resume, "NOTES_PAID", self.spent.flash))
        c.report.update(epoch=34, generation=76, last_grant=g.id, terminal_review=proof,
                        prefix=dict(sha256=resume.NOTES_PREFIX,bytes=983), continuity_digest=state,
                        confirmed_hash=confirmed, pending=resume.PENDING.copy(),
                        proofs=[hashed(u["receipt"]) for u in units], isolate=hashed(proof))
        with patch.object(restart,"studies",side_effect=AssertionError("study charged twice")):
            self.obj = c.obj = restart.terms(c.report, c.book, c.now)
        self.next = replace(g, id=key("span-block",c.obj["id"],0,state),
                            flash_paid_micro=self.spent.flash, terra_spent=self.spent.terra)

    def test_inherits_only_existing_window_paid_study_and_inbox(self):
        c, o = self.c, self.obj
        self.assertEqual(resume.finding(self.view, c.report), self.proof)
        self.assertFalse(c.report["ready"])
        self.assertEqual(c.bind()[1], self.spent)
        self.assertEqual(resume.stage(self.view, c.report, self.next), self.proof)
        self.assertEqual(refresh.fee(o), 0)
        self.assertEqual(terminal.inbox_boundary(resume,o,c.now,c.now+20),web.INBOX)
        self.assertEqual(restart.terms(c.report,c.book,c.now+1),o)
        for k in ("study","until","funding","pair","material","reading","context","owl","initiatives"):
            self.assertEqual(o[k], self.parent[k])
        self.assertFalse(refresh.required(o))
        self.assertEqual(self.last["state"],"unknown")
        self.assertTrue(ledger.quarantined(dict(self.last, state="quarantined", quarantine=self.proof)))

    def test_rejects_lost_delivery_changed_action_or_second_uncertain_call(self):
        for row,field,new in (
                (self.last,"role","responder"), (self.last,"thread",uuid4()), (self.last,"tools",["x"]),
                (self.last,"response","reply"), (self.last,"cancel_at",3),
                (self.last["receipt"],"usage",{"out_tok":1}), (self.last["receipt"],"retries",2),
                (self.reply,"state","failed"), (self.reply,"notice",None), (self.reply,"grouped_into",uuid4()),
                (self.parts[0],"reason","other"), (self.parts[1],"state","unknown"),
                (self.parts[1],"notice",None), (self.jobs[0],"pending",True), (self.jobs[1],"partial",True),
                (self.jobs[2],"request",self.last["request"]), (self.jobs[3],"epoch",33),
                (self.units[2],"accounting","unknown"), (self.units[3],"presented",2),
                (self.c.report,"epoch",33), (self.c.report,"generation",77),
                (self.c.report,"confirmed_hash",hashed({})), (self.c.report,"continuity_digest",hashed("other"))):
            with self.subTest(field=field), patch.dict(row,{field:new}):
                self.assertIsNone(resume.finding(self.view,self.c.report))
        self.assertEqual(resume.finding(self.view,self.c.report),self.proof)

    def test_no_refund_relabel_extension_or_reuse_of_an_old_hold(self):
        c, o = self.c, self.obj
        for k,v in (("allow",resume.RECAP), ("allow",review.ALLOW), ("allow",resume.ALLOW),
                    ("terra_spent",self.spent.terra-1), ("paid_micro_cny",self.spent.flash-1),
                    ("prefix",hashed("other")), ("id",uuid4()), ("until",o["until"]+1),
                    ("study",uuid4()), ("agency","other"), ("pair",hashed("another"))):
            with self.subTest(key=k), self.assertRaises(Rejected):
                c.bind(**{k:v})
        for when in (review.NOTES.authorized-1, review.NOTES.until-span.MINIMUM+1):
            with self.assertRaises(Rejected):
                restart.terms(c.report,c.book,when)
        for changes in ({"notes":False},{"sent":1},{"receipt":hashed("other")},{"responder":True}):
            bad = dict(self.proof,**changes)
            self.assertFalse(resume.matches(o,bad))
            self.assertFalse(ledger.quarantined(dict(self.last,state="quarantined",quarantine=bad)))
        with self.assertRaises(Rejected):
            resume.stage(self.view,c.report,replace(self.next,terra_spent=self.spent.terra-1))
        with self.assertRaises(Rejected):
            restart.terms(c.report,replace(c.book,isolated_tokens=3*TERRA_HOLD),c.now)

    def test_monitor_requires_unchanged_inbox_and_five_holds(self):
        c, o = self.c, self.obj
        folder = self.root / ("span-"+self.parent["id"])
        folder.mkdir(mode=0o700)
        owner.save(folder,"authority",{"terms":self.parent,"stamp":hashed(self.parent)})
        auth=dict(terms=o,stamp=hashed(o),started=c.now,terminal=self.proof)
        old=c.template[1]
        for i in (1,2):
            carry=dict(old["carry"],span=o["id"],authority=auth["stamp"],block=i,
                       study=o["study"],until=web.UNTIL,inbox_start=web.INBOX,isolated_tokens=5*TERRA_HOLD)
            info=dict(carry=carry,start=c.now+i)
            seal=dict(ok=False,reason=resume.PHASE) if i==1 else dict(ok=True,reason="rounds")
            args=(self.root/"current",auth,info,self.next,old,seal)
            self.assertFalse(readout.funded_boundary(*args))
            for changes in (dict(study_debit=1),dict(inbox_start=c.now),dict(isolated_tokens=4*TERRA_HOLD)):
                with patch.dict(carry,changes), self.assertRaises(Rejected):
                    readout.funded_boundary(*args)
