"""Scoped SSE cap and one-way rebind. No network, user credentials or private inputs."""
from dataclasses import asdict,replace
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import unittest

import test_period_span
from deep_fixture import chat
from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import EXTENDED_MICRO,Grant
from pisces_h01.continuity.providers import secure_http as http, deep_wire as wire
from pisces_h01.continuity.providers.tariff import companion
from sandbox import period_span as span,managed_period as owner


class FlashScope(unittest.TestCase):
    def test_D06_C13_successor_locked_to_sealed_parent_and_original_deadline(self):
        sample=test_period_span.SpanTests()
        sample.setUp()
        old=sample.obj
        start=sample.now
        prior=span.next_grant(sample.g,sample.m,uuid4(),start,start+10800,sample.c,live=False)
        later=replace(sample.m,terra=sample.m.terra+334,flash=sample.m.flash+140,groups=2)
        record=dict(carry=dict(sample.prior["carry"],authority=hashed(old),span=old["id"],
                         until=old["until"],block=1),authority=asdict(prior),
                         original_guard=old["guard"],previous=old["generation"],start=start)
        report=dict(sample.report,last_grant=prior.id,generation=old["generation"]+1,
                    wide_archive=True,prefix=dict(sha256=hashed(uuid4())))
        successor=dict(old,schema=span.SUCCESSOR,allow=span.FOLLOW,id=uuid4(),previous=prior.id,
               generation=report["generation"],prefix=report["prefix"]["sha256"],
               predecessor_span=old["id"],flash_output=15000,wide=True,**later.terms())
        now=start+920
        def bind(ancestor=old,**values):
            return span.bind(dict(successor,**values),report,(prior,record),later,
                             now,sample.target,ancestor=ancestor)
        self.assertEqual(bind(),hashed(successor))
        self.assertEqual(bind(flash_output=4096),hashed(dict(successor,flash_output=4096)))
        for k,v in dict(terra_spent=1,paid_micro_cny=1,initiatives=2,wide=False,
                    flash_output=True,until=old["until"]+1,target=hashed(uuid4()),
                    previous=sample.g.id,id=old["id"],predecessor_span=prior.id,
                    max_output=10000,allow=span.ALLOW,schema=span.SCHEMA).items():
            with self.subTest(k=k),self.assertRaises(Rejected):
                bind(**{k:v})
        for v in (4097,15001,10000):
            with self.assertRaises(Rejected):
                bind(flash_output=v)
        with self.assertRaises(Rejected):
            bind(ancestor=None)
        with self.assertRaises(Rejected):
            bind(ancestor=dict(old,schema=span.SUCCESSOR))
        with self.assertRaises(Rejected):
            span.bind({k:v for k,v in successor.items() if k in span.KEYS},
                        report,(prior,record),later,now,sample.target)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            user=base/("span-"+old["id"])
            group=base/("v2-"+prior.id)
            for d in (user,group):
                d.mkdir(mode=0o700)
                (d/"drain").touch(mode=0o600)
            owner.save(user,"authority",dict(terms=old,stamp=hashed(old),started=start))
            owner.save(user,"closed",dict(ok=True,automatic_resume=False,stopped=True,ended=now-1,
                       blocks=1,reason="drain",until=old["until"]))
            owner.save(group,"sealed",dict(reason="drain"))
            summary=dict(phase="drain",grant=prior.id,mailbox=0,unanswered=0,tools=0,queued=0,
                         inflight=0,failures=[])
            closed=dict(summary=summary,mail=dict(fault=False,unknown=False),report=dict(pending={}))
            owner.save(group,"drained",closed)
            self.assertEqual(span.prior_span(base,record,now),old)
            for change in (dict(original_guard=hashed(uuid4())),dict(previous=1),
                           dict(carry=dict(record["carry"],block=2))):
                with self.assertRaises(Rejected):
                    span.prior_span(base,dict(record,**change),now)
            paused=group/"drained"
            normal=paused.read_bytes()
            for k in ("mailbox","unanswered","tools","queued","inflight","failures"):
                paused.write_text(canonical(dict(closed,summary=dict(summary,**{k:1}))))
                with self.assertRaisesRegex(Rejected,"drain_pending"):
                    span.prior_span(base,record,now)
            paused.write_bytes(normal)
            (group/"halt").touch(mode=0o600)
            with self.assertRaisesRegex(Rejected,"not_drained"):
                span.prior_span(base,record,now)
        switched=span.next_grant(prior,later,uuid4(),now,now+10800,sample.c,
                                 live=False,output=15000)
        self.assertEqual(Grant.load(json.loads(canonical(asdict(switched)))),switched)
        self.assertEqual(switched.choices("deepseek","monolith"),
                         dict(receive=15000,inactivity_ms=300000,effort="max"))
        self.assertEqual(switched.choices("codex","responder"),prior.choices("codex","responder"))
        self.assertEqual((switched.terra_spent,switched.flash_paid_micro,switched.initiative_limit),
                         (later.terra,later.flash,1))
        for changes in (dict(effort="high"),dict(terra_spent=None),dict(receive=10000)):
            with self.assertRaises(Rejected):
                replace(switched,**changes)
        rolled=span.next_grant(switched,later,uuid4(),now+10800,now+21600,sample.c,live=False)
        self.assertEqual(rolled.profiles,switched.profiles)
        self.assertNotEqual(rolled.id,switched.id)
        quote=rolled.profiles[1].price(65536,15000)
        self.assertEqual(quote,251072)
        edge=replace(later,flash=EXTENDED_MICRO-quote+1)
        self.assertTrue(edge.room(4096))
        self.assertFalse(edge.room(15000))
        with self.assertRaises(Rejected):
            span.next_grant(switched,edge,uuid4(),now,now+10800,sample.c,live=False)

    def test_D06_M09_https_worker_revalidates_exact_wire_without_touching_credentials(self):
        profile=companion(1,"private",money=True,extended=True,output=15000)
        def verify(n=15000,label=http.PAIRED_LONG,effort="max",cap=None):
            opts=dict(enabled=True,stream=True,effort=effort,max_tokens=n)
            body=canonical(dict(model="deepseek-flash",thinking=dict(type="enabled"),
                messages=[dict(role="system",content="Synthetic"),dict(role="user",content="Question")],
                stream=True,stream_options=dict(include_usage=True),reasoning_effort=effort,
                tools=wire.definitions(),max_tokens=n if cap is None else cap)).encode()
            meta=dict(unit=uuid4(),wire=sha256(body).hexdigest(),profile=label,
                      options=opts,grant=hashed(uuid4()))
            return http.verify(meta,body,live=False)
        self.assertEqual(verify(),profile)
        self.assertEqual(verify(4096,"tools").max_output,4096)
        for opts in (dict(n=4096),dict(label="text"),dict(label="tools"),dict(n=15001),
                     dict(effort="high"),dict(cap=14999)):
            with self.subTest(opts=opts),self.assertRaises(Rejected):
                verify(**opts)
        for opts in (dict(money=True),dict(money=False,extended=True),{}):
            with self.assertRaises(Rejected):
                companion(1,"private",output=15000,**opts)

    def test_D02_D05_large_stream_accepted_only_with_long_profile_and_clean_end(self):
        msg=chat(body="A short ordinary answer.",opaque="x",tag="flash-test")
        start=msg.index(b'data: ',msg.index(b'"role":"assistant"'))
        end=msg.index(b'\r\n\r\n',start)+4
        frame=msg[start:end]
        n=14500
        stream=msg[:start]+frame*n+msg[end:]
        self.assertTrue(wire.WIRE<len(stream)<wire.LONG_WIRE)
        def decoder(long):
            return wire.Decoder(http.MODEL,True,lambda *_:None,long_stream=long)
        for long in (True,False):
            d=decoder(long)
            def send():
                for i in range(0,len(stream),8192):
                    d.feed(stream[i:i+8192])
            if not long:
                with self.assertRaisesRegex(Rejected,"body_limit"):
                    send()
                continue
            send()
            with self.assertRaisesRegex(Rejected,"incomplete_completion"):
                d.accepted(True)
            d.finish()
            text,tools=d.accepted(True)
            self.assertEqual(text["content"],"A short ordinary answer.")
            self.assertEqual(len(text["reasoning_content"]),n)
            self.assertEqual(tools,())
        d=decoder(True)
        with self.assertRaisesRegex(Rejected,"body_limit"):
            d.feed(b"x"*(wire.LONG_WIRE+1))
        with self.assertRaisesRegex(Rejected,"line_limit"):
            decoder(True).feed(b"x"*(wire.WIRE+1))
        with self.assertRaisesRegex(Rejected,"long_stream"):
            wire.Decoder("deepseek-v4-pro",True,lambda *_:None,long_stream=True)
