"""A reply just before a planned checkpoint. No request or delivery on the real services."""
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import unittest

from continuity_fixture import AsyncCase,invoke
from deep_fixture import HTTP,chat,profile
from pisces_h01 import budget
from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.continuity import feedback
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4,replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.compat import render
from sandbox import period_echo as echo,period_span as span,period_status as status
from sandbox.managed_period import read,save
from sandbox.native import Native
from test_managed_native import bash
import test_managed_direct as direct
import test_period_span


class ClosedProof(unittest.TestCase):
    def test_C11_M05_M09_C17_reject_changed_guard_binding_receipt_or_expired_grant(self):
        f=test_period_span.SpanTests()
        f.setUp()
        first=span.next_grant(f.g,f.m,uuid4(),f.now,f.now+10800,f.c,live=False)
        later=span.next_grant(first,f.m,uuid4(),f.now+1000,f.now+11800,f.c,live=False)
        self.assertNotEqual(first.id,later.id)
        post,request,out,owner,code,grant,root=[uuid4() for _ in range(7)]
        carry=dict(span=grant,block=3,authority=hashed(grant))
        frame=dict(grant=first.id,root=root,digest=hashed(code),confirmed_hash=hashed({post:"sent"}),
                   mail=dict(sent=1,unknown=False,fault=False))
        info=dict(authority=asdict(first),carry=carry,root=root,previous=3,instance="sim",
                  original_guard=hashed("synthetic"))
        pairing=hashed(owner)
        posts={out:(post,hashed("example"),"reply",1)}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/("v2-"+first.id)
            path.mkdir(mode=0o700)
            save(path,"grant",info)
            info=read(path/"grant")
            receipt=dict(grant=first.id,key=post)
            save(path,"mail-attempt-"+post,dict(receipt,out=out,purpose="reply",index=1,request=request))
            save(path,"mail-receipt-"+post,dict(receipt,status="delivered"))
            seal=dict(digest=frame["digest"],root=root,generation=4,replay_matches=True,ok=True,
                      pending={"unit":0},mail=frame["mail"],stopped=True)
            save(path,"sealed",seal)
            self.assertIsNone(echo.capture(path,info,frame,{},pairing))
            chain=echo.capture(path,info,frame,posts,pairing)
            self.assertNotIn("example",repr(chain))
            self.assertNotIn(owner,repr(chain))
            next_=dict(carry,block=4,previous=first.id)
            admission=dict(root=root,last_grant=first.id,continuity_digest=frame["digest"])
            self.assertEqual(chain.match(later,next_,admission,pairing),((first.id,[post]),posts))
            for args in ((later,next_,admission,hashed(uuid4())),
                         (first,next_,admission,pairing),
                         (later,dict(next_,block=5),admission,pairing),
                         (later,dict(next_,authority=hashed("other")),admission,pairing),
                         (later,next_,dict(admission,root=uuid4()),pairing),
                         (later,next_,dict(admission,continuity_digest=hashed("other")),pairing)):
                with self.assertRaises(Rejected):
                    chain.match(*args)
            current=path.parent/("v2-"+later.id)
            current.mkdir(mode=0o700)
            save(current,"grant",dict(info,previous=4,authority=asdict(later),
                                      previous_digest=frame["digest"],carry=next_))
            self.assertEqual(echo.verified_ids(current,later),{post})
            save(current,"reservation-001",dict(grant=later.id,request=request,epoch=4,role="monolith"))
            save(current,"paired-view-001",dict(grant=later.id,request=request,epoch=4,posts=[post]))
            shown={}
            messages,_=status.messages(current,later,{},presentations=shown)
            self.assertEqual((messages["delivered"],messages["visible_posts"]), (0,0))
            self.assertEqual((messages["previous_visible_posts"],shown[request]),(1,1))
            with self.assertRaises(Rejected):
                echo.capture(path,info,dict(frame,confirmed_hash=hashed({})),posts,pairing)
            with self.assertRaises(Rejected):
                echo.capture(path,info,frame,{out:(post,hashed("example"),"share",1)},pairing)
            receipt_path=path/("mail-receipt-"+post)
            receipt_path.write_text(canonical(dict(receipt,status="unconfirmed")))
            with self.assertRaises(Rejected):
                echo.capture(path,info,frame,posts,pairing)
            with self.assertRaises(Rejected):
                echo.verified_ids(current,later)


class Crossing(AsyncCase):
    setUp=direct.Direct.setUp
    post=direct.Direct.post
    count=direct.Direct.count

    def test_C01_M01_M05_D02_delivered_words_cross_once_and_change_the_next_native_action(self):
        a,b=direct.nonce(5),direct.nonce(6)
        async def run():
            question="Try the color "+a
            answer="I can check "+b
            prompt=[]
            async def reply(packet,active,q):
                if packet.envelope["role"]!="responder":
                    return "A suggestion."
                system,body=render(packet,g.grant,False)
                self.assertIn(question,body)
                self.assertNotIn(answer,body)
                prompt.append(dict(system=system,input=json.loads(body)))
                return answer
            async with self.env(paired_dm=True,respond=reply) as (j,t,g,p):
                async with Host(g,self.native) as h:
                    dm=Paired(h,self.store,self.start)
                    self.post(question)
                    ident=await dm.poll()
                    await dm.respond()
                    self.assertEqual(j.get("reply",ident).data["state"],"simulated")
                    self.assertIsNone(j.get("access","feedback."+ident))
                    previous=(g.grant.id,[ident])
                    self.assertEqual(self.count(),1)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
            first=j.checksum()
            self.assertEqual(replay(self.control).checksum(),first)
            self.assertEqual(j.events[j.frontier]["kind"],"runtime.stopped")
            self.assertTrue(budget.snapshot(self.control.directory)["paused"])
            cap=self.control.directory/budget.FILENAME
            cap.rename(cap.with_name("closed-1.sqlite"))
            n=Native(self.home,resume=True,personal=True)
            self.addCleanup(n.stop)
            # No provider history or responder grant is copied into the new owner.
            async with self.env(paired_dm=True,profile=profile()) as (j,t,g,p):
                self.assertEqual(j.epoch,2)
                inv=invoke(t)
                self.assertFalse(feedback.read(j,g.grant,inv))
                self.assertFalse(feedback.read(j,g.grant,inv,(previous[0],[uuid4()])))
                self.assertFalse(feedback.read(j,g.grant,invoke(t,"responder"),previous))
                g.previous_feedback=previous
                def respond(calls):
                    current=json.loads(calls[-1]["messages"][-1]["content"])["input"][-1]
                    context=json.loads(current["content"].split("\n",1)[1])
                    recent,=context["paired_feedback"]["recent"]
                    self.assertEqual(recent["received"],question)
                    sent,=recent["parts"]
                    self.assertEqual((sent["text"],sent["state"]),(answer,"simulated"))
                    left=recent["received"].split()[-1]
                    right=sent["text"].split()[-1]
                    return chat(bash("printf '%s' "+left+right+" > choice\nFINAL='kept'"))
                service=HTTP(respond)
                g.providers["deepseek"]=DeepSeek(p.profile,service)
                async with Host(g,n) as host:
                    result=await host.step(t)
                    if service.failure:
                        raise service.failure
                    self.assertEqual((result.code,result.finish),(0,"local_final"),result)
                    self.assertEqual((n.work/"choice").read_text(),a+b)
                    self.assertEqual(len(service.calls),1)
                    receipt=j.get("access","feedback."+ident).data
                    self.assertEqual(receipt["request"],result.units[0])
                    self.assertFalse(feedback.read(j,g.grant,invoke(t),previous))
                    self.assertEqual(self.count(),1)
                    self.assertEqual(len(j.items("reply")),1)
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
                    self.assertEqual(len(prompt),1)
                    self.assertEqual(g.grant.purpose,"synthetic")
                    self.assertFalse(service.external)
                    wire=service.calls[0]
                    self.assertNotIn("reasoning_content",canonical(wire))
                    self.assertNotIn("reasoning_content",canonical(prompt))
                    if os.environ.get("H01_EVIDENCE"):
                        product=dict(schema="pisces.synthetic.handoff/1",external=False,
                            native=True,peer="simulated",slack="simulated",
                            question=question,answer=answer,reply_input=prompt[0],
                            autonomous_input=wire,complete_presentation=receipt["state"]=="presented",
                            simulated_posts=self.count(),replay_matches=True,
                            file_value=(n.work/"choice").read_text(),autonomous_calls=len(service.calls))
                        path=Path(os.environ["H01_EVIDENCE"])/"synthetic-handoff.json"
                        body=json.dumps(product,ensure_ascii=False,indent=2,sort_keys=True)
                        path.write_text(body.replace(str(self.home),"<synthetic-home>")+"\n")
        asyncio.run(asyncio.wait_for(run(),100))
