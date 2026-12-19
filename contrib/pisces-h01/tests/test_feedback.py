"""No inference about delivery from an authored draft, even in private."""
import unittest

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity import feedback
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.runtime import session
import test_managed_direct as direct
from test_workspace import continuity


class Outcomes(unittest.TestCase):
    def test_M05_C11_numeric_identifiers_never_leave_in_a_reply(self):
        from sandbox.slack_api import safe_text
        for value in ("The visitor prefers 12345678.","The revision is 12a3456789."):
            with self.assertRaisesRegex(Rejected,"outbound_filter"):
                safe_text(value,sending=True)
        for size in (4,5,6):
            value=direct.nonce(size)
            self.assertEqual(len(value),size*2)
            self.assertEqual(safe_text(value,sending=True),value)

    def test_M05_C11_only_an_ack_can_attach_words(self):
        for phase in ("queued","composing","composed","reserved","delivering",
                      "unknown","failed","dropped","no_reply","skipped"):
            got=feedback.product(None,dict(state=phase,content="not sent",out="draft"),True)
            self.assertEqual(got,dict(purpose="reply",index=1,state=phase))
        for real,state in ((False,"sent"),(True,"simulated")):
            with self.assertRaisesRegex(Rejected,"exchange_scope"):
                feedback.product(None,dict(state=state),real)


class Exchanges(AsyncCase):
    setUp=direct.Direct.setUp
    post=direct.Direct.post
    count=direct.Direct.count

    def test_M05_C11_body_requires_receipt_and_visible_budget(self):
        answer="The visitor prefers "+direct.nonce(4)+"."
        async def run(j,t,g,p):
            async def model(pkt,a,q):
                self.assertNotIn("paired_feedback",continuity(q))
                return answer if pkt.envelope["role"]=="responder" else "Visitor."
            p.respond=model
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post("Is there a visitor?")
                ident=await dm.poll()
                await dm.respond()
                raw=j.get("reply",ident).data
                self.assertEqual(raw["state"],"simulated")
                self.assertEqual(raw["body_hash"],hashed(answer))
                with session(self.control) as r:
                    r.drain()
                    for field,wrong in (("body_hash",hashed("other")),("notice",raw["incoming"])):
                        with self.assertRaisesRegex(Rejected,"exchange_proof|exchange_origin"):
                            feedback.product(r,dict(raw,**{field:wrong}),False,
                                             reply_to=raw["incoming"])
                inv=invoke(t)
                self.assertFalse(feedback.read(j,g.grant,invoke(t,"responder")))
                ready=feedback.read(j,g.grant,inv)
                self.assertEqual(ready[0][0]["parts"][0]["text"],answer)
                binding=g.sessions.bind(inv)
                packet,_=g.compiler.compile(inv,binding,uuid4(),10)
                small=Scheduling(context_bytes=max(1024,len(packet.raw)+64))
                old=g.compiler.cfg
                try:
                    g.compiler.cfg=small
                    tiny,_=g.compiler.compile(inv,binding,uuid4(),10,exchanges=ready)
                    self.assertTrue(any(x["kind"]=="paired_feedback" for x in tiny.manifest["omitted"]))
                    self.assertNotIn(answer,tiny.raw.decode())
                    self.assertFalse(j.get("access","feedback."+ident))
                finally:
                    g.compiler.cfg=old
                self.assertEqual(self.count(),1)
                self.assertNotIn(answer,canonical(j.get("reply",ident).data))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,paired_dm=True,options=dict(workspace=True))
