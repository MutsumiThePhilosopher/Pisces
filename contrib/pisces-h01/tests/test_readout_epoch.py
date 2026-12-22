"""The paired dashboard shows one budget window across blocks and maintenance."""
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from monitor import readout
from pisces_h01.codec import canonical,hashed,Rejected
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as store,period_span as span,period_epoch as epoch
import test_period_epoch


class FundedDisplay(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        case=test_period_epoch.Epoch()
        case.setUp()
        self.case=case
        self.now=case.now
        self.root=uuid4()
        self.instance=uuid4()
        self.obj=dict(case.obj,context=dict(case.obj["context"],terra_target_tokens=400000),
                      owl=epoch.OWL)
        digest,_,origin=case.bind(owl=epoch.OWL,context=self.obj["context"])
        self.assertEqual((digest,origin),(hashed(self.obj),self.now))
        self.old=self.save(case.template[0],case.book.prior,self.now-43000,
                           self.now-43000,1,case.book.prior["previous"],hashed("prior"))
        self.first=self.step(self.old,self.obj,self.now,1,span.Meter())

    def save(self,g,obj,start,origin,block,previous,prefix):
        if block==1:
            folder=self.base/("span-"+obj["id"])
            folder.mkdir(mode=0o700)
            store.save(folder,"authority",dict(terms=obj,stamp=hashed(obj),started=start))
        carry=dict(span=obj["id"],authority=hashed(obj),previous=previous,block=block,
                   origin=origin,inbox_start=origin,until=obj["until"],
                   **{k:obj[k] for k in ("study","material","target","export","owl","agency") if k in obj})
        info=dict(original_guard=obj["guard"],instance=self.instance,authority=asdict(g),
                  root=self.root,previous_digest=prefix,previous=obj["generation"]+block-1,
                  start=start,end=min(start+10800,obj["until"]),carry=carry)
        path=self.base/("v2-"+g.id)
        path.mkdir(mode=0o700)
        store.save(path,"grant",info)
        return path,info,g

    def step(self,current,obj,start,block,spent):
        old,info,g=current
        digest=hashed(uuid4())
        mail=dict(attempts=0,unknown=False,sent=0,simulated=0,proof=hashed({}))
        store.save(old,"drained",dict(grant=g.id,root=self.root,digest=digest,
                   proof=[],report=dict(used=0),mail=mail,confirmed_hash=hashed({})))
        store.save(old,"sealed",dict(generation=info["previous"]+1,root=self.root,digest=digest,
                   replay_matches=True,stopped=True,ok=True,pending={},reason="drain" if block==1 else "rounds"))
        live=span.next_grant(g,spent,uuid4(),start,start+10800,self.case.c.c,live=False,
                   target=524288,terra_target_tokens=400000,output=obj["flash_output"],owl=epoch.OWL,
                   unlimited=obj["initiatives"]==epoch.UNLIMITED)
        return self.save(live,obj,start,self.now,block,g.id,digest)

    def test_signed_uncapped_view_survives_spending_and_rejects_changed_scope(self):
        ident=uuid4()
        terms=dict(self.obj,id=ident,initiatives=epoch.UNLIMITED,
                   funding=dict(self.obj["funding"],id=ident))
        grant=span.next_grant(self.old[2],span.Meter(),uuid4(),self.now,self.now+10800,
                self.case.c.c,live=False,target=524288,terra_target_tokens=400000,
                output=terms["flash_output"],owl=epoch.OWL,unlimited=True)
        current=self.save(grant,terms,self.now,self.now,1,self.old[2].id,self.first[1]["previous_digest"])
        self.assertEqual(list(readout.prior_periods(current)),[])
        with self.assertRaisesRegex(Rejected,"initiative_authority"):
            list(readout.prior_periods((*current[:2],replace(grant,initiative_limit=3))))
        spent=span.Meter(groups=5,flash=4505,terra=300,submitted=5)
        second=self.step(current,terms,self.now+10800,2,spent)
        self.assertEqual(len(list(readout.prior_periods(second))),1)
        self.assertEqual(second[2].flash_paid_micro,4505)

    def test_unified_seal_and_display_require_same_mode_as_signed_terms(self):
        ident=uuid4()
        terms=dict(self.obj,id=ident,agency=epoch.UNIFIED,funding=dict(self.obj["funding"],id=ident))
        grant=span.next_grant(self.old[2],span.Meter(),uuid4(),self.now,self.now+10800,
            self.case.c.c,live=False,target=524288,terra_target_tokens=400000,output=terms["flash_output"],
            owl=epoch.OWL,agency=epoch.UNIFIED)
        path,info,g=self.save(grant,terms,self.now,self.now,1,self.old[2].id,self.first[1]["previous_digest"])
        folder=self.base/("span-"+ident)
        digest=hashed(uuid4())
        mail=dict(attempts=0,unknown=False,sent=0,simulated=0,proof=hashed({}))
        summary=dict(grant=g.id,started=1,ended=1,failures=[],unanswered=0,mailbox=0,
                     tools=0,queued=0,inflight=0,computing=False)
        store.save(path,"drained",dict(grant=g.id,root=self.root,digest=digest,summary=summary,
                   proof=[],report=dict(used=0),mail=mail,confirmed_hash=hashed({})))
        generation=info["previous"]+1
        store.save(path,"sealed",dict(generation=generation,epoch=generation,root=self.root,digest=digest,
                   replay_matches=True,stopped=True,ok=True,pending={},reason="rounds",mail=mail))
        store.save(folder,"closed",dict(ok=True,stopped=True,automatic_resume=False,
                   reason="rounds",blocks=1,until=terms["until"],ended=self.now+5))
        report=dict(self.case.report,last_grant=g.id,epoch=generation,generation=generation,
                    continuity_digest=digest)
        self.assertEqual(epoch.closed(self.base,report,self.now+6),(terms,info["carry"],"rounds"))
        self.assertFalse(list(readout.prior_periods((path,info,g))))
        for altered in (dict(info["carry"],agency=False),{k:v for k,v in info["carry"].items() if k!="agency"}):
            changed=dict(info,carry=altered)
            (path/"grant").write_text(canonical(changed))
            with self.assertRaisesRegex(Rejected,"agency_authority"):
                epoch.closed(self.base,report,self.now+6)
            with self.assertRaisesRegex(Rejected,"agency_authority"):
                list(readout.prior_periods((path,changed,g)))

    def test_no_incomplete_view_or_old_epoch_leak(self):
        self.assertEqual(list(readout.prior_periods(self.first)),[])
        view=dict(active=True,reserved=0,rows=[])
        readout.call_view(view,self.first)
        self.assertNotIn("call_incomplete",view)
        self.assertEqual(view["history"],[])
        p,info,g=self.first
        carry=info["carry"]
        for change in (dict(previous_digest=hashed("incorrect")),dict(previous=1),
                       *(dict(carry=dict(carry,**x)) for x in (
                             dict(authority=hashed("other")),dict(origin=self.now-1),
                             dict(target=hashed("different")),dict(owl=False),dict(block=2)))):
            with self.subTest(fields=list(change)),self.assertRaises(Rejected):
                list(readout.prior_periods((p,dict(info,**change),g)))

    def test_same_funding_retains_blocks_and_maintenance_only(self):
        spent=span.Meter(23000,15000,1,4,0,1,3)
        second=self.step(self.first,self.obj,self.now+10800,2,spent)
        previous=list(readout.prior_periods(second))
        self.assertEqual([x[0][0] for x in previous],[self.first[0]])
        terms=dict(self.obj,id=uuid4(),schema=epoch.CONTINUE,allow=epoch.FOLLOW,
                   previous=second[2].id,generation=second[1]["previous"]+1,
                   predecessor_span=self.obj["id"],**spent.terms())
        third=self.step(second,terms,self.now+11500,1,spent)
        self.assertEqual([x[0][0] for x in readout.prior_periods(third)],
                         [second[0],self.first[0]])
        p,info,g=third
        for k,v in (("pair",hashed("different")),("funding",dict(terms["funding"],id=uuid4()))):
            bad=dict(terms,**{k:v},id=uuid4())
            folder=self.base/("span-"+bad["id"])
            folder.mkdir(mode=0o700)
            store.save(folder,"authority",dict(terms=bad,stamp=hashed(bad),started=info["start"]))
            changed=dict(info,carry=dict(info["carry"],span=bad["id"],authority=hashed(bad)))
            with self.subTest(field=k),self.assertRaisesRegex(Rejected,"epoch_continuation"):
                list(readout.prior_periods((p,changed,g)))

    def test_explicit_output_only_transition_keeps_history(self):
        spent=span.Meter(30210,89715,0,7,1,1,3)
        amended=dict(self.obj,id=uuid4(),schema=epoch.RESIZE,allow=epoch.RAISE_OUTPUT,
                     previous=self.first[2].id,generation=self.first[1]["previous"]+1,
                     predecessor_span=self.obj["id"],max_output=50000,flash_output=50000,
                     **spent.terms())
        second=self.step(self.first,amended,self.now+1000,1,spent)
        self.assertEqual(second[2].receive,50000)
        self.assertEqual([x[0][0] for x in readout.prior_periods(second)],[self.first[0]])
        view=dict(active=True,reserved=0,rows=[])
        readout.call_view(view,second)
        self.assertNotIn("call_incomplete",view)
        self.assertEqual(len(view["history"]),1)
        with self.assertRaises(Rejected):
            list(readout.prior_periods((*second[:2],self.first[2])))
