"""Explicit output-only successor, transport ceilings and resource accounting."""
from dataclasses import replace, asdict
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

from deep_fixture import chat
from pisces_h01.codec import canonical, hashed, Rejected
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant
from pisces_h01.continuity.providers import deep_wire as wire, secure_http as http, deep_history
from pisces_h01.continuity.providers.tariff import companion
from sandbox import period_span as span, period_epoch as epoch, period_channel
import test_period_epoch


class Amendment(unittest.TestCase):
    def setUp(self):
        c=self.c=test_period_epoch.Epoch()
        c.setUp()
        old=self.old=dict(c.obj,owl=epoch.OWL,context=dict(c.obj["context"],terra_target_tokens=400000))
        g=span.next_grant(c.template[0],span.Meter(),uuid4(),c.now,c.now+10800,c.c.c,
                 output=15000,live=False,target=524288,terra_target_tokens=400000,owl=epoch.OWL)
        self.prior=g
        c.template=(g,dict(carry=dict(c.c.prior["carry"],span=old["id"],block=1,
                            authority=hashed(old),until=old["until"],owl=epoch.OWL)))
        spent=self.spent=span.Meter(90531,852738,1,28,1,2,14)
        c.book=replace(c.book,prior=old,end="drain",inbox=c.now,
                          checkpoints={old["previous"]:spent,g.id:span.Meter()})
        c.report.update(generation=old["generation"]+1,last_grant=g.id)
        c.obj=dict(old,schema=epoch.RESIZE,id=uuid4(),allow=epoch.RAISE_OUTPUT,previous=g.id,
              predecessor_span=old["id"],generation=c.report["generation"],max_output=50000,
              flash_output=50000,**spent.terms())
        c.now+=600

    def test_only_exact_amendment_at_a_verified_idle_boundary(self):
        c=self.c
        self.assertEqual(c.bind(),(hashed(c.obj),self.spent,c.now-600))
        self.assertLess(len(canonical(c.obj).encode()),2048)
        for k,v in dict(allow=epoch.FOLLOW,schema=epoch.CONTINUE,terra_spent=0,paid_micro_cny=1,
             maximum=50000,initiatives=3,until=c.obj["until"]+1,flash_output=15000,
             max_output=49999,owl=False,study=uuid4(),pair=hashed(uuid4()),
             funding=dict(c.obj["funding"],anchor=self.prior.id),
             context=dict(c.obj["context"],terra_target_tokens=470000)).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                c.bind(**{k:v})
        with self.assertRaises(Rejected):
            c.bind(schema=epoch.CONTINUE,allow=epoch.FOLLOW)
        with self.assertRaises(Rejected):
            c.bind(max_output=50001,flash_output=50001)
        old=c.book
        for end in ("time_margin","segment_failed","halt","budget"):
            c.book=replace(old,end=end)
            with self.subTest(end=end),self.assertRaises(Rejected):
                c.bind()
        self.assertFalse(epoch.same_scope(c.obj,c.obj))
        self.assertTrue(epoch.same_scope(dict(c.obj,schema=epoch.CONTINUE,allow=epoch.FOLLOW),c.obj))

    def test_separate_holds_old_permissions_and_no_renewal(self):
        c=self.c
        def roll(g,spend):
            return span.next_grant(g,spend,uuid4(),c.now,c.now+10800,c.c.c,output=50000,
                   target=524288,terra_target_tokens=400000,live=False,owl=epoch.OWL)
        active=roll(self.prior,self.spent)
        self.assertEqual(self.prior.receive,15000)
        self.assertEqual(active.receive,50000)
        self.assertEqual(active.flash_paid_micro,self.spent.flash)
        self.assertEqual(active.terra_spent,self.spent.terra)
        self.assertEqual(active.initiative_limit,2)
        self.assertEqual(roll(active,self.spent).receive,50000)
        for g in (self.prior,active):
            self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))).fingerprint,g.fingerprint)
            self.assertTrue(g.managed_image and g.paired_dm)
            self.assertEqual([x.target for x in g.profiles],[400000,524288])
            self.assertFalse(g.web_reads)
            self.assertEqual(g.choices("codex","responder"),dict(receive=2048,inactivity_ms=63000,effort="high"))
            for lane in ("codex","deepseek"):
                self.assertEqual(g.choices(lane,"monolith"),dict(receive=g.receive,inactivity_ms=300000,effort="max"))
        b=active.profiles[1]
        held=b.price(524288,50000)
        self.assertEqual(held,1448576)
        self.assertTrue(replace(self.spent,flash=b.cost_cap-held).room(50000,target=524288))
        with self.assertRaises(Rejected):
            roll(self.prior,replace(self.spent,flash=b.cost_cap-held+1))
        for cfg in (dict(receive=15000),dict(effort="high"),dict(ordinary_receive=50000),
                    dict(profiles=(self.prior.profiles[0],b))):
            with self.subTest(fields=list(cfg)),self.assertRaises(Rejected):
                replace(active,**cfg)

    def test_private_50000_routes_cannot_be_selected_by_a_model(self):
        b=companion(1,"private",money=True,extended=True,target=524288,output=50000)
        opts=dict(enabled=True,stream=True,effort="max",max_tokens=50000)
        body=deep_history.request_body(b.model,"max",50000,[dict(role="system",content="Synthetic"),
                  dict(role="user",content="Query")],stream=True,enabled=True)
        meta=dict(unit=uuid4(),wire=sha256(body).hexdigest(),profile=http.PAIRED_50K,
                  options=opts,grant=hashed(uuid4()),context_target_tokens=524288)
        self.assertEqual(http.verify(meta,body,live=False),b)
        for change in (dict(profile=http.PAIRED_NATIVE),dict(profile=http.PAIRED_LONG),
                       dict(context_target_tokens=131072),dict(options=dict(opts,effort="high")),
                       dict(options=dict(opts,stream=False)),dict(options=dict(opts,max_tokens=50001)),
                       dict(options=dict(opts,max_tokens=15000)),dict(options=dict(opts,enabled=False))):
            with self.subTest(fields=list(change)),self.assertRaises(Rejected):
                http.verify(dict(meta,**change),body,live=False)
        with self.assertRaises(Rejected):
            companion(1,"private",money=True,extended=True,output=50000)

    def test_50k_fragmented_sse_limit_and_framing(self):
        sample=chat(body="Done.",opaque="x"*126,tag="flash-50000",completion=50000)
        start=sample.index(b'data: ',sample.index(b'"role":"assistant"'))
        end=sample.index(b'\r\n\r\n',start)+4
        frame=sample[start:end].replace(b"x"*126,b"x")
        # Response overhead exceeds the pre-amendment 12 MiB limit.
        frame=frame.replace(b'"delta":',b'"delta":'+b" "*152)
        stream=sample[:start]+frame*49990+sample[end:]
        self.assertTrue(wire.LONG_WIRE<len(stream)<wire.PAIRED_WIRE)
        def decoder(extended):
            return wire.Decoder(http.MODEL,True,lambda *_:None,long_stream=True,paired_stream=extended)
        old=decoder(False)
        with self.assertRaisesRegex(Rejected,"body_limit"):
            old.feed(stream)
        current=decoder(True)
        for i in range(0,len(stream),8192):
            current.feed(stream[i:i+8192])
        self.assertGreater(current.frames,49990)
        with self.assertRaises(Rejected):
            current.accepted(True)
        current.finish()
        msg,tools=current.accepted(True)
        self.assertEqual((msg["content"],tools,current.usage["out_tok"]),("Done.",(),50000))
        self.assertEqual(len(msg["reasoning_content"]),49990)
        broken=decoder(True)
        broken.frames=broken.frame_limit
        with self.assertRaisesRegex(Rejected,"frame_sequence"):
            broken.feed(frame)
        with self.assertRaises(Rejected):
            wire.Decoder(http.MODEL,True,lambda *_:None,paired_stream=True)
        with self.assertRaisesRegex(Rejected,"line_limit"):
            decoder(True).feed(b"X"*(wire.WIRE+1))

    def test_rejected_metered_overrun_is_billed_no_effect_or_silent_refund(self):
        from pisces_h01.continuity.native import terminal_limit
        b=companion(1,"private",money=True,extended=True,target=524288,output=50000)
        receipt=dict(state="rejected",reason="output_limit",calls=1,retries=0,remote_end=True,
               harness_end=True,protocol=dict(tail="stop"),usage=dict(in_tok=1124,out_tok=50001,
                                                                      cached=1024,uncached=100))
        held=b.price(b.max_input,50000)
        actual=b.price(1124,50001,1024)
        u=dict(role="monolith",receive=50000,presented={},accounting="known",provider="deepseek",
               state="rejected",receipt=receipt,held=held,amount=actual)
        self.assertTrue(terminal_limit(u))
        def settle(proof):
            s=SimpleNamespace(hold=held+930,draining=False,grant=SimpleNamespace(
                              flash_paid_micro=930,backends=dict(deepseek=b)))
            period_channel.Authority.settle_flash(s,SimpleNamespace(e=dict(provider="deepseek",receive=50000)),proof)
            return s.draining,s.hold
        self.assertEqual(settle(receipt),(False,actual+930))
        for bad in (dict(remote_end=False),dict(calls=2),dict(retries=1),dict(protocol={}),
                    dict(usage=dict(receipt["usage"],uncached=102)),
                    dict(usage=dict(receipt["usage"],out_tok=500000))):
            proof=dict(receipt,**bad)
            self.assertEqual(settle(proof),(True,held+930))
        self.assertFalse(terminal_limit(dict(u,amount=held+1)))
