import unittest
from types import SimpleNamespace as NS
from dataclasses import replace
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from deep_fixture import profile, HTTP, chat
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.providers.deepseek import HTTPResult
from test_window_ladder import workload, label
from pisces_h01.codec import hashed, Fault, Rejected

from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.context_budget import ContextBudget


class Rollover(AsyncCase):
    def exercise(self,outcome):
        capacity=128*1024
        backend=window(profile(calls=4,buffer_seconds=450),capacity)
        first=[label() for _ in range(3)]
        second=[label() for _ in range(3)]

        async def run(j,tid,g,p):
            old=None
            def receive(calls):
                if len(calls)==1:
                    return chat("first entry")
                # The previous, settled segment is still alive at handover.
                self.assertIs(next(iter(a.transcripts.values())),old)
                self.assertEqual(old.anchor,hashed(old.messages))
                self.assertIsNotNone(old.timer)
                if outcome=="unknown":
                    return chat("cut",include=False)
                if outcome=="rejected":
                    return HTTPResult(413)
                return chat("second entry")
            http=HTTP(receive)
            a=g.providers["deepseek"]=DeepSeek(p.profile,http)
            one=await g.submit(invoke(tid,body=workload("deepseek",80,first)))
            self.assertTrue(one.usable,one.receipt.reason)
            old=next(iter(a.transcripts.values()))
            previous=old.anchor
            two=await g.submit(invoke(tid,body=workload("deepseek",80,second)))
            if http.failure:
                raise http.failure
            self.assertEqual(len(http.calls),2)
            self.assertEqual(two.receipt.protocol["rollover"],"context_boundary")
            budget=two.receipt.protocol["context_budget"]
            self.assertGreater(budget["cold_from_bytes"],two.receipt.protocol["wire_bytes"])
            self.assertEqual(budget["estimated_input_tokens"],two.receipt.protocol["capacity"]["input_tokens"])
            sent=str(http.calls[1])
            self.assertTrue(all(sent.count(k)==1 for k in second))
            self.assertTrue(all(k not in sent for k in first))
            self.assertEqual(two.usable,outcome=="success",two.receipt.reason)
            if outcome=="rejected":
                self.assertEqual(two.receipt.reason,"http_413")
                self.assertIs(next(iter(a.transcripts.values())),old)
                self.assertEqual(old.anchor,previous)
                self.assertEqual(hashed(old.messages),previous)
            else:
                self.assertFalse(old.messages)
                self.assertIsNone(old.timer)
                if outcome=="unknown":
                    self.assertFalse(a.transcripts)
                    self.assertEqual(j.get("unit",two.id).data["state"],"unknown")
                else:
                    self.assertNotEqual(next(iter(a.transcripts.values())).anchor,previous)
        self.drive(run,profile=backend,calls=4,receive=10000,scheduling=Scheduling().window(capacity))

    def test_V14_accept(self):
        self.exercise("success")

    def test_V14_explicit_denial(self):
        self.exercise("rejected")

    def test_V14_uncertain_end(self):
        self.exercise("unknown")


class ContextBudgetTest(unittest.TestCase):
    def test_chinese_wire_is_not_rejected_using_token_window_as_bytes(self):
        src = ('这个观察来自真实工具回执。' * 80).encode()
        b = ContextBudget(len(src), 1024, 128)
        self.assertGreater(len(src), 1024 - 128)
        self.assertTrue(b.accepts_wire(src))
        self.assertFalse(b.accepts_wire(src + b'x'))
        d = b.diagnostic(src)
        self.assertEqual(d['wire_bytes'], len(src))
        self.assertEqual(d['nominal_input_tokens'], 896)
        self.assertIsNone(d['estimated_input_tokens'])

    def test_rollover_retains_old_until_replacement_commits(self):
        # Use the real current scope, protocol and encoder: Owl's older mock
        # predates withdrawal versions and cannot validate a legal transcript.
        a=DeepSeek(profile(mode="text",max_input=8192,context_window=1024),HTTP([]),stream=False)
        envelope=dict(session="s",role="monolith",effort="high",receive=64,request="first",
            segment="run1",model=a.profile.model,mode=a.profile.mode,policy="offline",epoch=1,
            identity="isolated",grant="synthetic",generation=1,thread="t",seq=1)
        packet=NS(envelope=envelope,manifest=dict(domains=["synthetic"],system_hash=hashed("source"),
                                                  withdrawal_version=2))
        data=dict(system="source",messages=[dict(role="user",content="旧"*800)])
        old,history,checks,_,_,_=a.select(packet,data)
        old.commit(packet,history,checks,dict(role="assistant",content="ok"))
        a.transcripts["s"]=old
        digest=old.anchor
        envelope.update(request="second",seq=2,segment="run2")
        # Compute the exact independent cold envelope length. The previous
        # request will exceed it, while the replacement fits on the boundary.
        fresh=dict(system="source",messages=[dict(role="user",content="新")])
        cold=DeepSeek(a.profile,HTTP([]),stream=False)
        _,_,_,cold_body,_,_=cold.select(packet,fresh)
        self.assertGreater(len(cold_body),512)
        a.profile=replace(a.profile,max_input=len(cold_body))
        with patch.object(a,"drop",wraps=a.drop) as drop:
            segment,_,_,body,reason,d=a.select(packet,fresh)
            self.assertEqual(reason,"context_boundary")
            self.assertEqual(body,cold_body)
            self.assertEqual(d["wire_bytes"],len(cold_body))
            self.assertGreater(d["cold_from_bytes"],d["wire_bytes"])
            self.assertIsNot(segment,old)
            self.assertIs(a.transcripts["s"],old)
            for n in (len(cold_body)-1,512):
                a.profile=replace(a.profile,max_input=n)
                with self.assertRaisesRegex((Fault,Rejected),"provider_input_limit"):
                    a.select(packet,fresh)
                self.assertIs(a.transcripts["s"],old)
                self.assertEqual(old.anchor,digest)
                self.assertEqual(hashed(old.messages),digest)
            drop.assert_not_called()
            # Retention never wins over a withdrawal, even if the new input
            # cannot be admitted and no replacement exists.
            packet.manifest["withdrawal_version"]+=1
            with self.assertRaisesRegex((Fault,Rejected),"provider_input_limit"):
                a.select(packet,fresh)
            self.assertNotIn("s",a.transcripts)
            self.assertEqual(old.messages,[])
            drop.assert_called_once_with("s",reason="source_withdrawn")

    def test_unknown_window_and_cold_boundary_visible(self):
        d = ContextBudget(1024, None, 128).diagnostic(b'short', cold_from_bytes=2048)
        self.assertEqual(d['cold_from_bytes'], 2048)
        self.assertIsNone(d['nominal_input_tokens'])
        self.assertIsNone(d['estimated_input_tokens'])
