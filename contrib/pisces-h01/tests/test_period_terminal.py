"""Closed no-action provider turn, separated from a cancelled inbound reply."""
from dataclasses import replace
import unittest
from types import SimpleNamespace

import test_period_crossed
from monitor import readout
from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as owner,period_terminal as terminal,period_epoch as epoch
from sandbox import period_span as span,period_status,period_crossed


class Terminal(unittest.TestCase):
    def setUp(self):
        c = test_period_crossed.CrossedReceipt()
        c.setUp()
        self.c = c
        self.addCleanup(c.doCleanups)
        path,info,frame,seal = c.args
        # Synthetic host store only. Change the last two fixture positions so the
        # unsent note precedes the metered, final no-tool text receipt.
        proofs = []
        calls = []
        for n,source in enumerate((1,3,2),1):
            calls.append((owner.read(path/f"reservation-{source:03}"),owner.read(path/f"receipt-{source:03}")))
        calls[-1][1]["protocol"] = dict(tail="stop",counts=dict(calls=0,tool=0,content=5))
        for n,(q,r) in enumerate(calls,1):
            (path/f"reservation-{n:03}").write_text(canonical(dict(q,ordinal=n)))
            (path/f"receipt-{n:03}").write_text(canonical(r))
            proofs.append(hashed(r))
        frame["proof"] = proofs
        (path/"drained").write_text(canonical(frame))
        last = calls[-1][1]
        mark = seal["digest"]
        self.proof = dict(schema=terminal.PROOF,grant=c.g.id,state=mark,epoch=seal["epoch"],
                          request=last["request"],receipt=hashed(last),sent=1,evidence=hashed(uuid4()))
        self.report = dict(c.report,terminal_review=self.proof)
        self.report.pop("crossed_review")
        self.obj = dict(c.proposal,allow=terminal.RESIZE,schema=epoch.RESIZE,
                        max_output=50000,flash_output=50000,reviewed=hashed(self.proof))
        self.calls = calls

    def test_immutable_failure_with_receipts_can_only_continue_once(self):
        c,m = self.c,self.c.m
        path,info,frame,seal = c.args
        proof = self.proof
        self.assertTrue(terminal.verify(*c.args,proof))
        self.assertEqual(epoch.closed(m.base,self.report,c.now),(m.obj,info["carry"],"segment_failed"))
        book=replace(m.case.book,prior=m.obj,inbox=m.now,end="segment_failed",
                     checkpoints={m.obj["previous"]:c.spent})
        def bind(obj,report=self.report):
            return epoch.bind(obj,report,(c.g,info),book,c.now,m.case.c.target,m.case.pair)
        self.assertEqual(bind(self.obj),(hashed(self.obj),c.spent,m.now))
        for key,value in dict(allow=epoch.RAISE_OUTPUT,reviewed=hashed("other"),until=self.obj["until"]+1,
                     pair=hashed("different"),terra_spent=0,paid_micro_cny=0,previous=uuid4(),
                     generation=0,max_output=15000,flash_output=15000).items():
            with self.subTest(key=key), self.assertRaises(Rejected):
                bind(dict(self.obj,**{key:value}))
        with self.assertRaises(Rejected):
            bind(self.obj,c.report)
        for key,value in dict(schema="forged",state=hashed("changed"),grant=uuid4(),epoch=0,
                              receipt=hashed("wrong"),request=uuid4(),sent=2).items():
            with self.subTest(key=key),self.assertRaises(Rejected):
                terminal.verify(*c.args,dict(proof,**{key:value}))
        for key in ("tools","mailbox","computing","queued","inflight","unanswered"):
            with self.subTest(key=key),self.assertRaises(Rejected):
                terminal.verify(path,info,dict(frame,summary=dict(frame["summary"],**{key:1})),seal,proof)
        for key in ("fault","unknown"):
            mail=dict(frame["mail"],**{key:True})
            with self.subTest(key=key),self.assertRaises(Rejected):
                terminal.verify(path,info,dict(frame,mail=mail),dict(seal,mail=mail),proof)
        self.assertFalse(owner.read(path/"sealed")["ok"])
        self.assertEqual(span.Meter().add(list(period_status.usage_rows(path,c.g)),0,1,0),c.spent)

    def test_only_the_bound_successor_carries_the_review(self):
        c,m = self.c,self.c.m
        path,info,frame,seal = c.args
        g=span.next_grant(c.g,c.spent,uuid4(),c.now,c.now+10800,m.case.c.c,live=False,
                          target=524288,terra_target_tokens=400000,output=50000,owl=epoch.OWL)
        successor=m.save(g,self.obj,c.now,m.now,1,c.g.id,seal["digest"])
        auth=m.base/("span-"+self.obj["id"])/"authority"
        data=owner.read(auth)
        with self.assertRaises(Rejected):
            list(readout.prior_periods(successor))
        auth.write_text(canonical(dict(data,terminal=self.proof)))
        self.assertTrue(period_crossed.linked(*c.args,successor[1]))
        self.assertEqual([x[0][0] for x in readout.prior_periods(successor)],[path])
        with self.assertRaises(Rejected):
            period_crossed.linked(*c.args,dict(successor[1],previous_digest=hashed("other")))

    def test_replay_requires_short_text_no_action_and_zero_uncertainty(self):
        g=self.c.g
        _,_,frame,seal=self.c.args
        segment=uuid4()
        units=[dict(grant=g.id,request=q["request"],role=q["role"],provider=q["provider"],receipt=r,
                    state=r["state"],epoch=seal["epoch"],mode="tools",segment=segment,
                    presented=None if i==1 else 1,accounting="withdrawn" if i==1 else "known")
               for i,(q,r) in enumerate(self.calls)]
        service=dict(owner=seal["epoch"],segment=segment,role="monolith",reason="failed",code=78,
                     errors=[],state="closed",jobs=[],units=[t["request"] for t in units])
        rows=dict(service=[service],unit=units,action=[],reply=[dict(grant=g.id,state="sent")])
        view=SimpleNamespace(epoch=seal["epoch"],grant=g.id,
              items=lambda k:{n:SimpleNamespace(data=d) for n,d in enumerate(rows.get(k,()))})
        def proof():
            return terminal.finding(view,dict(ready=True,proofs=[hashed(x["receipt"]) for x in units],
                                              continuity_digest=seal["digest"]))
        self.assertEqual(proof()["request"],units[-1]["request"])
        for record,key,bad in ((service,"code",125),(service,"errors",["unexpected"]),
                               (rows["reply"][0],"state","unknown"),(units[1],"presented",1),
                               (units[-1]["receipt"]["protocol"]["counts"],"calls",1),
                               (units[-1]["receipt"]["protocol"]["counts"],"content",10),
                               (units[-1]["receipt"],"remote_end",False)):
            original,record[key]=record[key],bad
            with self.subTest(key=key):
                self.assertIsNone(proof())
            record[key]=original
        rows["action"].append(dict(grant=g.id,request=units[-1]["request"]))
        self.assertIsNone(proof())
