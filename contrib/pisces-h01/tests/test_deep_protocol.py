"""D01-D07. All HTTP bytes are synthetic, including protocol-only filler."""
from dataclasses import replace
import json
import secrets
import unittest

from continuity_fixture import AsyncCase, invoke, message
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.codec import canonical, Rejected
from pisces_h01.continuity.providers.deep_history import inspect, validate
from pisces_h01.continuity.providers.deep_wire import Decoder
from pisces_h01.continuity.providers.deepseek import DeepSeek, HTTPResult


def decode(raw,stream=True):
    progress=[]
    d=Decoder("deepseek-flash",stream,lambda *x:progress.append(x))
    for byte in raw:
        d.feed(bytes([byte]))
    d.finish()
    return d,progress


class Wire(unittest.TestCase):
    def test_D01_D07_fragmented_parallel_tools_usage_unicode(self):
        tools=[call("memory_read","index"),call("sandbox_job","printf 早上好")]
        for enabled in [True,False]:
            d,progress=decode(chat("标记",tools=tools,stream=enabled),enabled)
            msg,actions=d.accepted(True)
            self.assertEqual(msg["content"],"标记")
            self.assertEqual(msg["tool_calls"],tools)
            self.assertEqual([x["id"] for x in actions],[t["id"] for t in tools])
            self.assertEqual(actions[1]["value"],"printf 早上好")
            self.assertEqual(d.usage,dict(in_tok=142,out_tok=83,think_tok=62,cached=30,uncached=112))
            self.assertIn("tool",set(p[0] for p in progress))
            self.assertNotIn("opaque-marker",canonical(d.diagnostic()))
            self.assertNotIn("早上好",canonical(d.diagnostic()))
        # No reasoning count supplied by some versions. It is not equal to zero.
        raw=json.loads(chat("done",stream=False))
        raw["usage"].pop("completion_tokens_details")
        self.assertNotIn("think_tok",decode(canonical(raw).encode(),False)[0].usage)

    def test_D01_D05_closed_alphabet_and_invalid_tools(self):
        t=call("sandbox_job","cat book")
        partial={**t,"function":dict(name="sandbox_job",arguments='{"code":')}
        extra={**t,"function":dict(name="sandbox_job",arguments='{"code":"ls","authorization":"yes"}')}
        duplicate={**t,"function":dict(name="sandbox_job",arguments='{"code":"a","code":"b"}')}
        for args in [[t,t],[partial],[extra],[duplicate],[call("memory_read","../unexpected")],
                     [call("world_query","")],[call("exec","invalid")]]:
            with self.subTest(inputs=len(args)),self.assertRaises(Rejected):
                decode(chat(tools=args))[0].accepted(True)
        for raw in [chat("hi",include=False),chat("hi",terminal=False),chat("hi")+chat("tail"),
                    chat("hi",model="another"),chat("hi",finish="length"),
                    chat("hi",finish="tool_calls"),chat("hi",opaque=None),
                    chat("hi").replace(b'"prompt_cache_hit_tokens":30',b'"prompt_cache_hit_tokens":31'),
                    chat("hi").replace(b'"total_tokens":225',b'"total_tokens":333'),
                    chat("hi")[:-10]+b"data: \xff\xfe\n\n"]:
            with self.assertRaises(Rejected):
                decode(raw)[0].accepted(True)
        with self.assertRaises(Rejected):
            decode(chat(tools=[t]))[0].accepted(False)
        for fragment in (b": keep-alive\n\n",b"data: {}\n",b"data: [DONE]\n\n"):
            with self.assertRaises(Rejected):
                decode(fragment)

    def test_D04_omit_tool_less_reasoning_or_omit_feedback(self):
        msg=[dict(role="system",content="system"),dict(role="user",content="input"),
             dict(role="assistant",content="continued",reasoning_content="opaque"),
             dict(role="user",content="more")]
        self.assertFalse(validate(msg,True))
        with self.assertRaises(Rejected):
            validate(msg,False)
        msg[2].pop("reasoning_content")
        with self.assertRaises(Rejected):
            validate(msg,True)
        self.assertFalse(validate(msg,False))
        msg[2].update(reasoning_content="opaque",tool_calls=[call("world_query","tree")])
        with self.assertRaises(Rejected):
            validate(msg,True)

    def test_D01_heartbeat_duplicate_progress(self):
        # A legitimate repeated CJK token must not be deleted from a completion.
        raw=chat("字字")
        d,progress=decode(raw)
        self.assertEqual(d.accepted(True)[0]["content"],"字字")
        self.assertEqual([k for k,n in progress].count("content"),1)
        self.assertEqual(d.size["content"],6)


class Bound(AsyncCase):
    def test_D04_native_delta_requires_exact_warm_prefix(self):
        async def exercise(j,tid,g,p):
            a,b,c=["part-"+secrets.token_hex(6) for _ in range(3)]
            join="\n---\n"
            bodies=[a,a+join+b,c+join+b,c+join+b+join+a,c+join+b+join+a+join+b]
            service=HTTP([chat("ok") for _ in bodies])
            g.providers["deepseek"]=DeepSeek(p.profile,service)
            sid=invoke(tid).segment
            for i,body in enumerate(bodies):
                inv=invoke(tid,body=body)
                out=await g.submit(replace(inv,segment=sid) if i<4 else inv)
                self.assertTrue(out.usable,out)
                incoming=json.loads(service.calls[-1]["messages"][-1]["content"])["input"]
                self.assertEqual(incoming[0]["content"],[a,b,bodies[2],a,bodies[4]][i])
                self.assertIn("continuity data",incoming[-1]["content"])
                self.assertNotIn("opaque-marker",canonical(incoming))
        self.drive(exercise,profile=profile())

    def test_D03_D07_no_tools_and_high_max_meter(self):
        async def exercise(j,tid,g,p):
            service=HTTP([chat("ok",stream=False),chat("okay",stream=False),chat("third",stream=False)])
            a=g.providers["deepseek"]=DeepSeek(p.profile,service,stream=False)
            for role in ("monolith","monolith","responder"):
                out=await g.submit(invoke(tid,role=role))
                self.assertTrue(out.usable,out)
                self.assertEqual(out.receipt.effort_basis,"request_ack")
                self.assertEqual(out.receipt.calls,1)
            self.assertEqual([q["reasoning_effort"] for q in service.calls],["max","max","high"])
            self.assertEqual(service.calls[1]["messages"][2],dict(role="assistant",content="ok"))
            self.assertNotIn("opaque-marker",canonical(service.calls))
            self.assertNotIn("reasoning_content",canonical(service.calls))
            for r in service.calls:
                self.assertNotIn("tools",r)
                self.assertNotIn("sandbox_job(code)",r["messages"][0]["content"])
                self.assertFalse(r["stream"])
                self.assertNotIn("stream_options",r)
            self.assertEqual(g.ledger.report()["providers"]["deepseek"]["known"]["cached"],90)
            self.assertEqual(g.ledger.report()["providers"]["deepseek"]["billed"],2667)
            self.assertEqual(len(a.transcripts),2)
        # Synthetic integer tariff, not a representation of an actual invoice.
        self.drive(exercise,profile=profile("text",input_price=2000000,cache_price=10000,
                    output_price=8000000,tariff="test",cost_cap=2000000))

    def test_D05_M11_missing_usage_and_duplicate_response(self):
        async def exercise(j,tid,g,p):
            tag=secrets.token_hex(12)
            s=HTTP([chat("ok",tag=tag),chat("different",tag=tag),chat("hi",meter=False),
                    chat("more",include=False)])
            a=g.providers["deepseek"]=DeepSeek(p.profile,s)
            self.assertTrue((await g.submit(invoke(tid))).usable)
            segment=next(iter(a.transcripts.values()))
            saved=segment.anchor
            for reason in ("duplicate_completion","usage_incomplete","missing_tail"):
                r=await g.submit(invoke(tid))
                self.assertFalse(r.usable)
                self.assertEqual(r.receipt.reason,reason)
                self.assertEqual(segment.anchor,saved)
                self.assertNotIn("different",canonical(segment.messages))
                if reason in ("usage_incomplete","duplicate_completion"):
                    self.assertIsNone(r.receipt.usage)
            self.assertEqual(len(g.ledger.pending()),1)
            with self.assertRaisesRegex(Rejected,"reconciliation_required"):
                await g.submit(invoke(tid))
        self.drive(exercise,profile=profile())

    def test_D06_segment_rotation_revocation_no_private_egress(self):
        async def exercise(j,tid,g,p):
            marker=secrets.token_hex(8)
            s=HTTP([chat("first",opaque=marker),chat("next"),chat("again")])
            a=g.providers["deepseek"]=DeepSeek(p.profile,s)
            self.assertTrue((await g.submit(invoke(tid))).usable)
            segment=next(iter(a.transcripts.values()))
            segment.expiry=0
            res=await g.submit(invoke(tid))
            self.assertTrue(res.usable,res)
            self.assertEqual(res.receipt.protocol["rollover"],"expired")
            self.assertNotIn(marker,canonical(s.calls[1]))
            self.assertEqual(segment.messages,[])
            self.assertIn(tid,canonical(s.calls[1]))
            with self.assertRaisesRegex(Rejected,"export_denied"):
                await g.submit(invoke(tid,domains=("private",)))
            segment=next(iter(a.transcripts.values()))
            segment.messages[-1]["content"]="changed"
            bad=await g.submit(invoke(tid))
            self.assertFalse(bad.usable)
            self.assertEqual(bad.receipt.reason,"history_changed")
            self.assertEqual(len(s.calls),2)
            await a.revoke()
            self.assertFalse(a.transcripts)
            self.assertFalse((await g.submit(invoke(tid))).usable)
            self.assertEqual(len(s.calls),2)
        self.drive(exercise,profile=profile())

    def test_D07_effort_unsupported_rate_denial_no_retries(self):
        async def denied(j,tid,g,p):
            s=HTTP([])
            g.providers["deepseek"]=DeepSeek(p.profile,s)
            with self.assertRaisesRegex(Rejected,"unsupported_effort"):
                await g.submit(invoke(tid))
            self.assertFalse(s.calls)
        self.drive(denied,profile=profile(efforts=("high",)))
        async def limited(j,tid,g,p):
            s=HTTP([HTTPResult(429,61)])
            g.providers["deepseek"]=DeepSeek(p.profile,s)
            denial=await g.submit(invoke(tid))
            self.assertEqual(denial.receipt.reason,"http_429")
            self.assertEqual(denial.receipt.protocol["retry_after"],61)
            self.assertEqual((await g.submit(invoke(tid))).receipt.reason,"cooldown")
            self.assertEqual(g.ledger.remaining(),13)
            self.assertEqual(len(s.calls),1)
        self.drive(limited,profile=profile())

    def test_M09_actual_http_body_exit_check_and_denial(self):
        async def test(j,tid,g,p):
            transport=HTTP([chat("ok")])
            g.providers["deepseek"]=DeepSeek(p.profile,transport)
            self.assertTrue((await g.submit(invoke(tid))).usable)
            raw=transport.calls[0]
            for x in [dict(raw,base_url="https://elsewhere.invalid"),
                      dict(raw,reasoning_effort="low"),dict(raw,max_tokens=10001),
                      dict(raw,tools=[]),dict(raw,model="deepseek-unlisted"),
                      dict(raw,messages=raw["messages"]+[{"role":"user","content":"a","auth":"a"}])]:
                with self.assertRaises(Rejected):
                    inspect(canonical(x).encode(),p.profile,stream=True,enabled=True,
                            max_tokens=10000,effort="max")
            o=message(tid,"case",secrets.token_hex(8))
            await g.inbox.receive(replace(o,domain="slack"))
            with self.assertRaisesRegex(Rejected,"export_denied"):
                await g.submit(invoke(tid))
            self.assertEqual(len(transport.calls),1)
        self.drive(test,profile=profile())
