"""Offline replay tests for a single paid-study handoff. No live credentials or service."""
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.providers.tariff import estimates
from sandbox import deep_trial as trial,managed_period as owner,period_late
from sandbox import period_refresh as refresh,period_span as span,period_epoch as epoch
from monitor import readout
import test_output_amendment
import test_period_pair


def exercise(root,started,ok):
    ident=uuid4()
    folder=root/ident
    folder.mkdir(mode=0o700)
    start=started*1000
    owner.save(folder,"trial",dict(trial=ident,live=True,seed=ident,until_ms=start+900000,
                                  calls=10,cap=2000000))
    results=[]
    for mode in ("tools","text"):
        path=folder/mode
        path.mkdir(mode=0o700)
        profile=trial.config(mode,False)
        tools=mode=="tools"
        rows=[]
        for i in range(3):
            hold=profile.price(65536,4096)
            res=dict(at=start+i,number=i+1,hold=hold,unit=uuid4())
            usage=dict(in_tok=100,cached=25,uncached=75,out_tok=10)
            history=dict(assistants=i,opaque=i if tools else 0,feedback=int(tools),toolless=i)
            row=dict(res,sent_at=start+i,ended_at=start+i+1,status="terminal",http=200,
                     usage=usage,history=history,request_effort="max",quoted=estimates(trial.MODEL,usage))
            owner.save(path,f"reserve-{i+1:02}",res)
            owner.save(path,f"dispatch-{i+1:02}",dict(at=row["sent_at"],unit=row["unit"]))
            owner.save(path,f"outcome-{i+1:02}",row)
            rows.append(row)
        case=dict(first_used=True,pair_used=True,stopped=True,unknown=0,withheld=0,
                  finish="local_final" if ok else "proposal_rejected",code=0 if ok else 78,
                  units=3,tools=int(tools))
        status="PASS" if ok else "PARTIAL"
        result=dict(mode=mode,status=status,simulated=False,model=trial.MODEL,wire=rows,result=case,
                    currency="CNY",reserve_micro=3*hold)
        results.append(result)
        owner.save(path,"result",result)
    owner.save(folder,"report",dict(schema="pisces.synthetic.deepseek/1",trial=ident,external=True,
               synthetic=True,seed_hash=hashed(ident),start=start,end=start+1000,max_calls=10,
               price_cap_micro_cny=2000000,status=status,results=results))
    return ident


class Refresh(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.enterContext(patch.object(trial,"ROOT",self.root))
        prior=test_output_amendment.Amendment()
        prior.setUp()
        c=self.c=prior.c
        old=self.old=dict(c.obj,reading=hashed(uuid4()))
        g=span.next_grant(c.template[0],prior.spent,uuid4(),c.now,c.now+10800,c.c.c,
                 output=50000,live=False,target=524288,terra_target_tokens=400000,owl=epoch.OWL)
        carry=dict(c.template[1]["carry"],span=old["id"],authority=hashed(old),reading=old["reading"])
        c.template=(g,dict(carry=carry))
        spent=self.spent=span.Meter(973315,7246150,1,75,1,4,23)
        c.book=replace(c.book,prior=old,end=period_late.PHASE,
                       checkpoints={old["funding"]["anchor"]:spent,g.id:span.Meter()})
        c.report.update(generation=old["generation"]+1,last_grant=g.id)
        self.ids=[exercise(self.root,c.now,False),exercise(self.root,c.now+10,True)]
        c.now+=100
        proof=refresh.evidence(self.ids,old["funding"]["issued"],c.now,c.book.receipt)
        self.paid=replace(spent,flash=spent.flash+proof["peak_micro"])
        c.obj=dict(old,schema=refresh.SCHEMA,id=uuid4(),allow=refresh.ALLOW,previous=g.id,
                   predecessor_span=old["id"],generation=c.report["generation"],refresh=proof,
                   until=old["until"]+27000,study=self.ids[-1],**self.paid.terms())

    def test_carry_and_cost_include_partial_and_complete_study_once(self):
        c=self.c
        self.assertEqual(refresh.fee(c.obj),12*231)
        self.assertEqual(c.bind(),(hashed(c.obj),self.paid,c.book.inbox))
        self.assertLess(len(canonical(c.obj).encode()),2048)
        self.assertEqual(c.bind()[1],self.paid)
        self.assertEqual(c.book.spent(c.obj),self.spent)
        self.assertFalse(refresh.inherited(c.obj,c.obj,c.now))
        self.assertTrue(refresh.inherited(c.obj,self.old,c.now))
        with self.assertRaises(Rejected):
            c.bind(paid_micro_cny=self.spent.flash)

    def test_no_other_authority_or_later_expiry(self):
        c=self.c
        for k,v in dict(allow=period_late.FOLLOW,schema=epoch.CONTINUE,study=uuid4(),
                        terra_spent=0,initiatives=3,reading=hashed(uuid4()),pair=hashed(uuid4()),
                        funding=dict(self.old["funding"],issued=c.now),previous=uuid4(),
                        until=self.old["funding"]["issued"]+span.MAXIMUM+1,
                        max_output=15000,flash_output=15000,reviewed=hashed("old")).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                c.bind(**{k:v})
        self.assertFalse(refresh.inherited(c.obj,self.old,self.old["until"]))
        c.book=replace(c.book,end="drain")
        with self.assertRaises(Rejected):
            c.bind()

    def test_cannot_drop_failed_or_reprice_or_replay_an_exercise(self):
        c=self.c
        proof=c.obj["refresh"]
        for k,v in dict(trials=self.ids[1:],boundary=hashed("other"),peak_micro=1,
                        receipts=hashed("other"),extra=True).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                c.bind(refresh=dict(proof,**{k:v}))
        with self.assertRaises(Rejected):
            c.bind(refresh=dict(proof,trials=self.ids+self.ids[1:]))
        with self.assertRaises(Rejected):
            refresh.evidence(self.ids[:1],self.old["funding"]["issued"],c.now-95,c.book.receipt)
        p=self.root/self.ids[0]/"tools"/"outcome-01"
        p.write_text(canonical(dict(owner.read(p),status="unknown")))
        with self.assertRaises(Rejected):
            c.bind()

    def test_display_preserves_inbox_scope_and_charges(self):
        c=self.c
        folder=self.root/("span-"+self.old["id"])
        folder.mkdir(mode=0o700)
        owner.save(folder,"authority",dict(terms=self.old,stamp=hashed(self.old)))
        obj=c.obj
        older=c.template[1]
        old=older["carry"]
        old.update(inbox_start=c.book.inbox,origin=c.book.inbox)
        carry=dict(old,span=obj["id"],study=obj["study"],until=obj["until"],block=1,
                   authority=hashed(obj),study_debit=refresh.fee(obj))
        g=span.next_grant(c.template[0],self.paid,uuid4(),c.now,c.now+10800,c.c.c,
                 output=50000,live=False,target=524288,terra_target_tokens=400000,owl=epoch.OWL)
        def display(**changes):
            return readout.funded_boundary(self.root/"child",dict(terms=obj,started=c.now),
                  dict(carry=dict(carry,**changes)),g,older,
                  dict(reason=period_late.PHASE,ok=False,recovered=True))
        self.assertFalse(display())
        for k,v in dict(inbox_start=c.now,study_debit=0,study=self.old["study"]).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                display(**{k:v})

    def test_two_blocks_recount_one_study_debit_and_detect_a_missing_carry(self):
        legacy=test_period_pair.DualConsent()
        legacy.setUp()
        c=self.c
        obj=dict(c.obj,previous=legacy.first.id)
        folder=self.root/("span-"+obj["id"])
        folder.mkdir(mode=0o700)
        owner.save(folder,"authority",dict(terms=obj,stamp=hashed(obj),started=c.now))
        root=uuid4()
        guard=dict(instance=uuid4())
        prefix=dict(sha256=hashed(uuid4()))
        mail=dict(attempts=0,unknown=False,fault=False,sent=0,simulated=0,proof=hashed({}))
        def seal(g,n,previous=None):
            path=self.root/("v2-"+g.id)
            path.mkdir(mode=0o700)
            info=dict(authority=asdict(g),original_guard=hashed(guard),instance=guard["instance"],
                      root=root,previous=n-1,previous_digest=hashed(n-1))
            if previous:
                info["carry"]=dict(span=obj["id"],previous=previous,block=n-1,
                      authority=hashed(obj),study_debit=refresh.fee(obj))
            owner.save(path,"grant",info)
            owner.save(path,"drained",dict(grant=g.id,root=root,digest=hashed(n),mail=mail,
                       confirmed_hash=hashed({}),proof=[],report=dict(used=0,pending={}),
                       summary=dict(started=1)))
            owner.save(path,"sealed",dict(generation=n,root=root,digest=hashed(n),ok=True,
                       stopped=True,replay_matches=True,pending={},automatic_resume=False,
                       compatibility=dict(prefix=prefix)))
            return path
        seal(legacy.first,1)
        first=seal(c.template[0],2,legacy.first.id)
        g=replace(c.template[0],id=uuid4())
        seal(g,3,c.template[0].id)
        report=dict(last_grant=g.id,generation=3,guard_digest=hashed(guard),
                    continuity_digest=hashed(3),prefix=prefix,root=root)
        for _ in range(2):
            points={}
            total,_=span.account(self.root,guard,report,checkpoints=points)
            self.assertEqual((total.flash,points[legacy.first.id].flash,points[c.template[0].id].flash),
                             (refresh.fee(obj),refresh.fee(obj),0))
            self.assertEqual(epoch.before(total,points[legacy.first.id]),span.Meter(rounds=1))
        changed=owner.read(first/"grant")
        del changed["carry"]["study_debit"]
        (first/"grant").write_text(canonical(changed))
        with self.assertRaises(Rejected):
            span.account(self.root,guard,report)
