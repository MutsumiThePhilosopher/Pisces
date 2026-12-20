"""Materialize the actual pre-fix failure from an immutable release. Offline only."""
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

from native import BASE
from pisces_h01.codec import Rejected,hashed
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as owner,period_review as trace,period_span as span,sealed
from test_dual_vault import old_checkout
from test_period_mail import private_log
from test_period_vault import changes

LEGACY="a427be3bd4af193f7cb71175e28199c38855ceb4"
SYNTHETIC="""import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from deep_fixture import call,chat
class Synthetic:
    def respond(self,raw):
        return chat(tools=[call("sandbox_job","printf never > .restricted; printf ignored")])
"""


def make_fixture(base,slot):
    executable=old_checkout(base)/"deploy/pisces-night"
    p=subprocess.run([executable,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                     input=b"An unfinished comparison.",capture_output=True,timeout=150)
    if p.returncode:
        raise AssertionError((p.returncode,p.stderr[-240:]))
    checkout=base/"prior"
    archive=base/"pre-fix.tar"
    subprocess.run(["git","-C",BASE.parents[1],"archive","-o",archive,LEGACY],check=True,
        env=dict(PATH="/usr/bin:/bin",HOME=str(base),GIT_NO_REPLACE_OBJECTS="1"))
    with tarfile.open(archive) as tf:
        tf.extractall(checkout,filter="data")
    old=checkout/"contrib/pisces-h01"
    # Change only the offline model response. No controller, broker, verifier or grant mocks.
    (old/"tests/paired-flash").write_text(SYNTHETIC)
    p=subprocess.run([old/"deploy/pisces-continuity","--offline-budget",slot],
                      env=sealed.BASE_ENV,capture_output=True,timeout=160)
    if not (slot/"checkpoints/v2").exists():
        raise AssertionError((p.returncode,p.stderr[-180:],p.stdout[-250:]))
    return json.loads(p.stdout)


class LegacySeal(unittest.TestCase):
    def test_C13_M11_M13_failed_historical_tool_does_not_turn_into_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"slot"
            closed=make_fixture(base,slot)
            path,=slot.glob("v2-*")
            prefix=private_log(slot,2)
            snapshot=(path/"sealed").read_bytes()
            info,frame=owner.receipts(path)
            stamp=owner.read(path/"sealed")
            self.assertEqual(stamp["reason"],"segment_failed")
            self.assertEqual(stamp["failures"],["failed"])
            self.assertFalse(stamp["ok"] or stamp["automatic_resume"] or closed["ok"])
            self.assertTrue(stamp["stopped"] and stamp["replay_matches"])
            self.assertFalse(any(stamp["pending"].values()))
            refused,=[x["data"] for x in changes(slot,2,"action")
                      if x["data"].get("reason")=="protected_name"]
            self.assertFalse(refused["effects"] or refused.get("denial") or refused["pending"])
            self.assertEqual(refused["rc"],0)
            service,=[x["data"] for x in changes(slot,2,"service")
                      if x["data"].get("errors")==["unverified_tool"]]
            self.assertEqual(service["jobs"][-1],refused["id"])
            self.assertEqual(service["units"][-1],refused["request"])
            report=owner.entry("preflight",str(slot))
            self.assertTrue(report["ready"])
            self.assertFalse(report["live"] or report["automatic_resume"] or report["switch_approved"])
            self.assertFalse(report["new_effects"] or report["new_calls"])
            review=report["fault_review"]
            self.assertEqual(review["grant"],info["authority"]["id"])
            self.assertEqual(review["state"],stamp["digest"])
            self.assertEqual(review["receipt"],frame["proof"][-1])
            self.assertEqual(review["request"],refused["request"])
            self.assertEqual(review["epoch"],stamp["epoch"])
            self.assertEqual(owner.entry("preflight",str(slot))["fault_review"],review)
            self.assertTrue(trace.verify(path,info,frame,stamp,review))
            for field in ("unknown","fault"):
                with self.assertRaises(Rejected):
                    trace.verify(path,info,dict(frame,mail=dict(frame["mail"],**{field:True})),stamp,review)
            for field in ("inflight","queued","tools","unanswered","mailbox","computing"):
                with self.assertRaises(Rejected):
                    trace.verify(path,info,dict(frame,summary=dict(frame["summary"],**{field:1})),stamp,review)
            for change in (dict(epoch=1+review["epoch"]),dict(grant=uuid4()),dict(request=uuid4()),
                           dict(state=hashed("other")),dict(receipt=hashed("other")),dict(schema="other")):
                with self.assertRaises(Rejected):
                    trace.verify(path,info,frame,stamp,dict(review,**change))
            for change in (dict(automatic_resume=True),dict(pending={"unit":1}),dict(ok=True),
                           dict(stopped=False),dict(failures=[]),dict(recovered=True)):
                with self.assertRaises(Rejected):
                    trace.verify(path,info,frame,dict(stamp,**change),review)
            self.assertEqual(private_log(slot,2),prefix)
            self.assertEqual((path/"sealed").read_bytes(),snapshot)
            with self.assertRaisesRegex(Rejected,"incomplete_handoff"):
                owner.entry("offline-budget",str(slot))
            self.assertFalse((slot/"checkpoints/v3").exists())
            if os.environ.get("H01_EVIDENCE"):
                out=dict(baseline=LEGACY,external=False,simulated_provider=True,
                    reason=refused["reason"],relay=service["errors"],worker_rc=refused["rc"],
                    previous_terminal=stamp["reason"],replay_matches=True,ok=stamp["ok"],
                    direct_reopen_refused=True,review_replayed=True,automatic_resume=False,
                    new_calls=report["new_calls"],new_effects=report["new_effects"])
                (Path(os.environ["H01_EVIDENCE"])/"review-legacy.json").write_text(
                    json.dumps(out,sort_keys=True,indent=2)+"\n")


class Rebind(unittest.TestCase):
    def test_C13_D06_M07_recount_exactly_once_and_preserve_failure_on_owner_site(self):
        from dataclasses import asdict
        import test_period_span
        import test_period_pair
        from monitor import readout
        from pisces_h01.codec import canonical
        f=test_period_span.SpanTests()
        f.setUp()
        early=test_period_pair.DualConsent()
        early.setUp()
        first=early.first
        meter=span.Meter(terra=24000)
        original=span.next_grant(f.g,meter,uuid4(),f.now,f.now+10800,f.c,live=False)
        guard=dict(instance=uuid4())
        root=uuid4()
        terms=dict(f.obj,previous=f.g.id,guard=hashed(guard),**meter.terms())
        now=f.now+1850
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            def directory(name):
                path=base/name
                path.mkdir(mode=0o700)
                return path
            folder=directory("span-"+terms["id"])
            owner.save(folder,"authority",dict(terms=terms,stamp=hashed(terms),started=f.now))
            owner.save(folder,"closed",dict(ok=False,stopped=True,automatic_resume=False,
                blocks=1,ended=now-30,until=terms["until"],reason="segment_failed"))
            def install(grant,seq,before,start,end,prefix,provider,*,fail=False,carry=None):
                path=directory("v2-"+grant.id)
                info=dict(authority=asdict(grant),instance=guard["instance"],root=root,
                    original_guard=hashed(guard),previous_digest=before,previous=seq-1,start=start,
                    end=end,schema=owner.HANDOVER)
                if carry:
                    info.update(carry=carry)
                be=grant.backends[provider]
                job=uuid4()
                capacity=be.max_output
                args=dict(grant=grant.id,request=job,provider=provider,model=be.model,epoch=seq)
                owner.save(path,"grant",info)
                owner.save(path,"reservation-001",dict(args,ordinal=1,policy=grant.fingerprint,
                    role="monolith",effort="max",inactivity_ms=300000,
                    receive=capacity,held=be.price(be.max_input,capacity)))
                use=dict(in_tok=11900 if provider=="codex" else 13000,out_tok=100,cached=300)
                receipt=dict(args,state="completed",harness_end=True,remote_end=True,usage=use,
                    calls=1,retries=0,protocol=dict(tail="tool_calls",counts=dict(calls=1)))
                owner.save(path,"receipt-001",receipt)
                mail=dict(attempts=0,proof=hashed({}),sent=0,simulated=0,fault=False,unknown=False)
                phase="segment_failed" if fail else "budget"
                summary=dict(phase=phase,failures=["failed"] if fail else [],started=1,ended=1,
                    tools=0,queued=0,mailbox=0,inflight=0,computing=False,unanswered=0,
                    grant=grant.id,epoch=seq,role=None)
                dig=hashed([seq,job])
                frame=dict(root=root,grant=grant.id,epoch=seq,digest=dig,proof=[hashed(receipt)],
                    confirmed_hash=hashed({}),mail=mail,summary=summary,report=dict(used=1,pending={}))
                stamp=dict(generation=seq,root=root,ok=not fail,replay_matches=True,stopped=True,
                    pending={},reason=phase,digest=dig,epoch=seq,automatic_resume=False,mail=mail,
                    compatibility=dict(prefix=dict(sha256=prefix)),failures=summary["failures"])
                owner.save(path,"drained",frame)
                owner.save(path,"sealed",stamp)
                stored,ledger=owner.receipts(path)
                return path,stored,ledger,owner.read(path/"sealed"),receipt
            marker=hashed(uuid4())
            _,_,_,opening,_=install(first,terms["generation"]-1,hashed("old"),f.now-11000,
                    f.now-200,hashed("earlier"),"codex")
            _,_,_,head,_=install(f.g,terms["generation"],opening["digest"],f.now-8000,
                    f.now-200,terms["prefix"],"codex",carry=dict(origin=f.now-11000,previous=first.id))
            carry=dict(f.prior["carry"],origin=f.now-11000,span=terms["id"],block=1,
                       authority=hashed(terms),until=terms["until"],previous=f.g.id)
            path,info,frame,stamp,r=install(original,terms["generation"]+1,head["digest"],f.now+1,
                    f.now+10801,marker,"deepseek",fail=True,carry=carry)
            finding=dict(schema=trace.SCHEMA,grant=original.id,epoch=stamp["epoch"],state=stamp["digest"],
                         request=r["request"],receipt=hashed(r),evidence=hashed(uuid4()))
            report=dict(f.report,generation=stamp["generation"],last_grant=original.id,
                   guard_digest=hashed(guard),root=root,continuity_digest=stamp["digest"],
                   prefix=stamp["compatibility"]["prefix"],wide_archive=True,epoch=stamp["epoch"],
                   fault_review=finding)
            with self.assertRaisesRegex(Rejected,"closed_history"):
                span.account(base,guard,report)
            with self.assertRaises(Rejected):
                span.prior_span(base,info,now)
            balance,template=span.account(base,guard,report,review=finding)
            self.assertEqual(balance,span.Meter(24000,original.backends["deepseek"].price(13000,100,300),
                                               0,3,0,3,1))
            self.assertEqual(span.prior_span(base,info,now,review=finding),terms)
            obj=dict(terms,id=uuid4(),schema=span.REVIEW,allow=span.RESUME,predecessor_span=terms["id"],
                     prefix=marker,previous=original.id,generation=stamp["generation"],flash_output=15000,
                     wide=True,incident=finding,**balance.terms())
            def bind(**kw):
                return span.bind(dict(obj,**kw),report,template,balance,now,f.target,ancestor=terms)
            self.assertEqual(bind(),hashed(obj))
            self.assertLess(len(canonical(obj).encode()),2048)
            self.assertEqual(bind(flash_output=4096),hashed(dict(obj,flash_output=4096)))
            for key,value in dict(incident=dict(finding,evidence=hashed("wrong")),allow=span.FOLLOW,
                                  schema=span.SUCCESSOR,until=obj["until"]+1,wide=False,terra_spent=0,
                                  paid_micro_cny=0,initiatives=4,target=hashed("wrong"),generation=7,
                                  previous=first.id,predecessor_span=first.id,flash_output=15001).items():
                with self.subTest(field=key),self.assertRaises(Rejected):
                    bind(**{key:value})
            with self.assertRaises(Rejected):
                span.prior_span(base,info,obj["until"],review=finding)
            # A historical replay must not grant startup, re-interpret a revocation or retry the first job.
            for parent in (folder,path):
                for name in ("drain","halt"):
                    (parent/name).touch(mode=0o600)
                    with self.assertRaises(Rejected):
                        span.prior_span(base,info,now,review=finding)
                    (parent/name).unlink()
            nextdir=directory("span-"+obj["id"])
            owner.save(nextdir,"authority",dict(terms=obj,stamp=hashed(obj),started=now))
            g=span.next_grant(original,balance,uuid4(),now,now+10800,f.c,live=False,output=15000)
            start=dict(carry,previous=original.id,authority=hashed(obj),span=obj["id"])
            nextpath,child,_,s,_=install(g,stamp["generation"]+1,stamp["digest"],now+1,
                           now+10801,hashed("child"),"codex",carry=start)
            self.assertTrue(trace.linked(path,info,frame,stamp,child))
            old=list(readout.prior_periods((nextpath,child,g)))
            self.assertEqual(len(old),3)
            self.assertEqual(old[0][1]["summary"]["failures"],["failed"])
            self.assertFalse(owner.read(path/"sealed")["ok"])
            for change in (dict(previous_digest=hashed("wrong")),dict(carry=dict(start,block=2)),
                           dict(previous=4),dict(carry=dict(start,authority=hashed("wrong")))):
                with self.assertRaises(Rejected):
                    list(readout.prior_periods((nextpath,dict(child,**change),g)))
            newer=dict(report,last_grant=g.id,generation=s["generation"],prefix=s["compatibility"]["prefix"],
                       continuity_digest=s["digest"],epoch=s["epoch"])
            revised,_=span.account(base,guard,newer,review=finding)
            self.assertEqual(revised.terra,36000)
            self.assertEqual(revised.flash,balance.flash)
            self.assertEqual(revised.submitted,4)
            with self.assertRaises(Rejected):
                span.account(base,guard,newer)
            with self.assertRaises(Rejected):
                span.prior_span(base,child,now+10,review=finding)
            # A later /3 loses its polls before the Slack HTTP call. It must
            # never be replayed as a successful period, or receive new money.
            from sandbox import period_window as clock
            from sandbox.slack_pair import atomic
            def put(file,value):
                atomic(file,canonical(value).encode())
            frame2=owner.read(nextpath/"drained")
            frame2["mail"].update(polls=20,fault=True,received=0)
            s.update(ok=False,mail=frame2["mail"])
            put(nextpath/"drained",frame2)
            put(nextpath/"sealed",s)
            pulse=dict(done=True,grant=g.id,mail=dict(polls=20,received=0,last_poll=0,
                                                    fault=True,unknown=False))
            owner.save(nextpath,"pulse",pulse)
            closed=dict(ok=False,stopped=True,automatic_resume=False,blocks=1,ended=now+810,
                        until=obj["until"],reason="budget")
            owner.save(nextdir,"closed",closed)
            t=now+900
            prior,proof,floor=clock.evidence(base,newer,t)
            self.assertEqual((prior,floor),(obj,child["start"]))
            with self.assertRaises(Rejected):
                span.account(base,guard,newer,review=finding)
            with self.assertRaises(Rejected):
                span.account(base,guard,newer,review=finding,window=hashed("fake"))
            counted,parent=span.account(base,guard,newer,review=finding,window=proof)
            self.assertEqual(counted,revised)
            repaired=dict(prior,id=uuid4(),window=proof,schema=clock.SCHEMA,allow=clock.ALLOW,
                          previous=g.id,predecessor_span=prior["id"],generation=s["generation"],
                          prefix=newer["prefix"]["sha256"],**counted.terms())
            del repaired["incident"]
            def check(**kw):
                return span.bind(dict(repaired,**kw),newer,parent,counted,t,f.target,
                                 ancestor=prior,window=proof)
            self.assertEqual(check(),hashed(repaired))
            self.assertLess(len(canonical(repaired).encode()),2048)
            for key,value in dict(terra_spent=0,paid_micro_cny=0,window=hashed("wrong"),
                       allow=span.FOLLOW,until=prior["until"]+1,predecessor_span=first.id,
                       wide=False,flash_output=4096,target=hashed("other")).items():
                with self.subTest(k=key),self.assertRaises(Rejected):
                    check(**{key:value})
            for patch in (dict(last_poll=floor),dict(unknown=True),dict(polls=0),dict(received=1)):
                put(nextpath/"pulse",dict(pulse,mail=dict(pulse["mail"],**patch)))
                with self.assertRaises(Rejected):
                    clock.evidence(base,newer,t)
            put(nextpath/"pulse",pulse)
            with self.assertRaises(Rejected):
                clock.evidence(base,newer,repaired["until"])
            for k in ("halt","drain","owner-revoked"):
                (nextpath/k).touch(mode=0o600)
                with self.assertRaises(Rejected):
                    clock.evidence(base,newer,t)
                (nextpath/k).unlink()
            third=directory("span-"+repaired["id"])
            owner.save(third,"authority",dict(terms=repaired,stamp=check(),started=t))
            after=span.next_grant(g,counted,uuid4(),t,t+10800,f.c,live=False,output=15000)
            state=dict(start,previous=g.id,authority=check(),span=repaired["id"],inbox_start=floor)
            lastpath,last,_,terminal,_=install(after,s["generation"]+1,s["digest"],t+1,t+10801,
                                              hashed("last"),"deepseek",carry=state)
            self.assertEqual(len(list(readout.prior_periods((lastpath,last,after)))),4)
            self.assertFalse(owner.read(nextpath/"sealed")["ok"])
            with self.assertRaises(Rejected):
                clock.linked(nextpath,child,frame2,s,dict(last,carry=dict(state,inbox_start=floor-1)))
            final=dict(newer,last_grant=after.id,generation=terminal["generation"],
                       prefix=terminal["compatibility"]["prefix"],continuity_digest=terminal["digest"],
                       epoch=terminal["epoch"])
            later,_=span.account(base,guard,final,review=finding,window=proof)
            self.assertEqual(later.submitted,counted.submitted+1)
            # Maintenance can only cross a real idle drain; clocks and money do not restart.
            closed3=dict(closed,ok=True,reason="drain",ended=t+600)
            owner.save(third,"closed",closed3)
            now3=t+660
            with self.assertRaises(Rejected):
                clock.maintenance(base,final,now3)
            ended=owner.read(lastpath/"drained")
            ended["summary"]["phase"]="drain"
            put(lastpath/"drained",ended)
            put(lastpath/"sealed",dict(terminal,reason="drain"))
            for d in (lastpath,third):
                (d/"drain").touch(mode=0o600)
            old,checkreview,oldfloor=clock.maintenance(base,final,now3)
            self.assertEqual((old,checkreview,oldfloor),(repaired,finding,floor))
            follow=dict(old,id=uuid4(),allow=span.FOLLOW,schema=span.SUCCESSOR,
                    predecessor_span=old["id"],prefix=final["prefix"]["sha256"],
                    previous=after.id,generation=terminal["generation"],**later.terms())
            _,tpl=span.account(base,guard,final,review=finding,window=proof)
            def finish(**kw):
                return span.bind(dict(follow,**kw),final,tpl,later,now3,f.target,ancestor=old,window=proof)
            self.assertEqual(finish(),hashed(follow))
            for k,v in dict(until=follow["until"]+1,window=hashed("retry"),paid_micro_cny=0,
                            study=uuid4(),target=hashed("new"),initiatives=4,flash_output=4096).items():
                with self.subTest(maintenance=k),self.assertRaises(Rejected):
                    finish(**{k:v})
            # A separately approved observation window after the same clean
            # drain can extend time once, without resetting a budget or cursor.
            extension=dict(follow,schema=span.OBSERVE,allow=span.SUPERVISED,
                           until=old["until"]+span.MAX_EXTENSION)
            after_expiry=old["until"]+90
            with self.assertRaises(Rejected):
                clock.maintenance(base,final,after_expiry)
            self.assertEqual(clock.maintenance(base,final,after_expiry,supervised=True),
                             (repaired,finding,floor))
            def watch(**kw):
                return span.bind(dict(extension,**kw),final,tpl,later,after_expiry,f.target,
                                 ancestor=old,window=proof)
            self.assertEqual(watch(),hashed(extension))
            for k,v in dict(allow=span.FOLLOW,until=extension["until"]+1,
                            paid_micro_cny=0,terra_spent=0,window=hashed("other"),initiatives=4,
                            flash_output=4096,schema=span.SUCCESSOR,previous=uuid4()).items():
                with self.subTest(window=k),self.assertRaises(Rejected):
                    watch(**{k:v})
            self.assertFalse(span.window_scope(dict(extension,until=extension["until"]+1),extension))
            self.assertTrue(span.window_scope(dict(follow,until=extension["until"]),extension))
            fourth=directory("span-"+extension["id"])
            owner.save(fourth,"authority",dict(terms=extension,stamp=watch(),started=after_expiry))
            extended=span.next_grant(after,later,uuid4(),after_expiry,extension["until"],f.c,
                                     live=False,output=15000)
            chain=dict(state,previous=after.id,authority=watch(),span=extension["id"],
                       until=extension["until"])
            newpath,e,_,out,_=install(extended,terminal["generation"]+1,terminal["digest"],
                            after_expiry+1,extension["until"],hashed("observed"),"codex",carry=chain)
            self.assertEqual(len(list(readout.prior_periods((newpath,e,extended)))),4)
            with self.assertRaises(Rejected):
                list(readout.prior_periods((newpath,dict(e,carry=dict(chain,inbox_start=floor-1)),extended)))
            newest=dict(final,last_grant=extended.id,generation=out["generation"],
                        prefix=out["compatibility"]["prefix"],continuity_digest=out["digest"],
                        epoch=out["epoch"])
            owner.save(fourth,"closed",dict(closed3,until=extension["until"],ended=after_expiry+500))
            frame4=owner.read(newpath/"drained")
            frame4["summary"]["phase"]="drain"
            put(newpath/"drained",frame4)
            put(newpath/"sealed",dict(out,reason="drain"))
            for d in (newpath,fourth):
                (d/"drain").touch(mode=0o600)
            self.assertEqual(clock.maintenance(base,newest,after_expiry+510),(extension,finding,floor))
            with self.assertRaises(Rejected):
                clock.maintenance(base,newest,after_expiry+510,supervised=True)
            total,_=span.account(base,guard,newest,review=finding,window=proof)
            self.assertEqual((total.submitted,total.terra,total.flash),
                             (later.submitted+1,later.terra+12000,later.flash))
            for d in (lastpath,third):
                (d/"halt").touch(mode=0o600)
                with self.assertRaises(Rejected):
                    clock.maintenance(base,final,after_expiry,supervised=True)
                with self.assertRaises(Rejected):
                    clock.maintenance(base,final,now3)
                (d/"halt").unlink()
            for key,value in dict(unanswered=1,mailbox=1,tools=1,failures=["failed"],inflight=1).items():
                put(lastpath/"drained",dict(ended,summary=dict(ended["summary"],**{key:value})))
                with self.assertRaises(Rejected):
                    clock.maintenance(base,final,now3)
            # A historical queued shutdown coexists with both earlier failures.
            # The signed review is supplied by replay. Its external evidence is
            # a real reservation, final receipt, two markers, and a closed span.
            from sandbox import period_queue as queue
            put(lastpath/"drained",ended)
            when=after_expiry+530
            at=(when-60)*1000
            for file,ms in [(newpath/"reservation-001",at-5000),(newpath/"receipt-001",at+1000),
                            (newpath/"drain",at-30),(fourth/"drain",at-50)]:
                os.utime(file,ns=(ms*1000000,ms*1000000))
            mark=dict(schema=queue.PROOF,grant=extended.id,epoch=newest["epoch"],state=out["digest"],
                  request=owner.read(newpath/"receipt-001")["request"],at=at,
                  receipt=frame4["proof"][-1],evidence=hashed(uuid4()))
            newest["queue_review"]=mark
            frame4["mail"].update(received=0)
            frame4["summary"].update(phase="segment_failed",failures=["failed"])
            stamp4=dict(out,ok=False,reason="segment_failed",failures=["failed"],mail=frame4["mail"])
            put(newpath/"drained",frame4)
            put(newpath/"sealed",stamp4)
            put(fourth/"closed",dict(closed3,ok=False,reason="segment_failed",
                                     until=extension["until"],ended=when-30))
            def verify_queue(**changes):
                return clock.maintenance(base,dict(newest,**changes),when)
            self.assertEqual(verify_queue(),(extension,finding,floor))
            with self.assertRaises(Rejected):
                verify_queue(queue_review=None)
            with self.assertRaises(Rejected):
                clock.maintenance(base,newest,when,supervised=True)
            for field,value in dict(request=uuid4(),at=at+4000,grant=uuid4(),receipt=hashed([]),
                                    epoch=mark["epoch"]+1,state=hashed("altered")).items():
                with self.subTest(changed=field),self.assertRaises(Rejected):
                    verify_queue(queue_review=dict(mark,**{field:value}))
            for site in (newpath,fourth):
                (site/"halt").touch(mode=0o600)
                with self.assertRaises(Rejected):
                    verify_queue()
                (site/"halt").unlink()
            for k,v in dict(unanswered=1,tools=1,queued=1,failures=["other"],inflight=1).items():
                put(newpath/"drained",dict(frame4,summary=dict(frame4["summary"],**{k:v})))
                with self.assertRaises(Rejected):
                    verify_queue()
            put(newpath/"drained",frame4)
            balance,template=span.account(base,guard,newest,review=finding,window=proof)
            self.assertEqual(balance,total)
            terms6=dict(extension,schema=queue.SCHEMA,allow=queue.ALLOW,withdrawal=mark,
                        id=uuid4(),previous=extended.id,generation=newest["generation"],
                        predecessor_span=extension["id"],prefix=newest["prefix"]["sha256"],**balance.terms())
            def accept(**changes):
                return span.bind(dict(terms6,**changes),newest,template,balance,when,f.target,
                                 ancestor=extension,window=proof)
            self.assertEqual(accept(),hashed(terms6))
            for k,v in dict(allow=span.FOLLOW,until=terms6["until"]+1,previous=uuid4(),terra_spent=0,
                            paid_micro_cny=0,withdrawal=dict(mark,evidence=hashed(uuid4())),
                            schema=span.OBSERVE,window=hashed(uuid4())).items():
                with self.subTest(authority=k),self.assertRaises(Rejected):
                    accept(**{k:v})
            fifth=directory("span-"+terms6["id"])
            owner.save(fifth,"authority",dict(terms=terms6,stamp=accept(),started=when))
            next6=span.next_grant(extended,balance,uuid4(),when,terms6["until"],f.c,
                                  live=False,output=15000)
            chain6=dict(chain,previous=extended.id,authority=accept(),span=terms6["id"])
            path6,e6,_,out6,_=install(next6,out["generation"]+1,out["digest"],when+1,
                                 terms6["until"],hashed("linked"),"codex",carry=chain6)
            self.assertEqual(len(list(readout.prior_periods((path6,e6,next6)))),4)
            report6=dict(newest,last_grant=next6.id,generation=out6["generation"],
                        prefix=out6["compatibility"]["prefix"],continuity_digest=out6["digest"],
                        epoch=out6["epoch"])
            del report6["queue_review"]
            renewed,_=span.account(base,guard,report6,review=finding,window=proof)
            self.assertEqual(renewed.terra,balance.terra+12000)
            self.assertEqual(renewed.flash,balance.flash)
            self.assertFalse(owner.read(newpath/"sealed")["ok"])
            with self.assertRaises(Rejected):
                queue.linked(newpath,e,frame4,stamp4,dict(e6,carry=dict(chain6,inbox_start=floor-1)))
