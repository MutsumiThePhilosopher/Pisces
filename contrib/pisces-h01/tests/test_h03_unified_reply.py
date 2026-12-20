"""Synthetic Paired -> Host -> scheduled Monolith -> guarded local Exchange."""
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.outer_reply_proof import slot
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from sandbox import slack_gate
import test_managed_direct as base


class UnifiedReply(AsyncCase):
    setUp = base.Direct.setUp
    post = base.Direct.post
    count = base.Direct.count

    def scenario(self, arm):
        roles = []
        async def run(j, subject, g, terra):
            parts = ("I have the eastern reading.", "The western inlet still needs a second check.")
            body = "NO_REPLY" if arm == "none" else "\n[[next]]\n".join(parts)
            async def model(pkt, activity, wire):
                e = pkt.envelope
                roles.append((e["role"],e["thread"],e["provider"]))
                self.assertIn("Can you bring me up to date on the inlet?", pkt.raw.decode())
                if arm == "edited":
                    from pisces_h01.continuity.communication import CONVERSATION
                    from pisces_h01.continuity.inbox import Observation
                    old = j.get("inbox",job["source"],required=True).data["observation"]
                    await g.inbox.receive(Observation("paired.dm",job["segment"],2,j.clock(),
                        "Correction: west, not east.", "synthetic", phase="edited",
                        effects=(CONVERSATION,), threads=(subject,dm.thread), refs=tuple(old["refs"])))
                code = "continuity reply <<'MESSAGE'\n"+body+"\nMESSAGE"
                flash = e["provider"] == "deepseek"
                return bound_receipt(pkt, "completed", effective=e["effort"], activity=uuid4(),
                    response=None if flash else "```bash\n"+code+"\n```",
                    tools=(dict(id="call_reply", name="sandbox_job", value=code),) if flash else (),
                    usage=dict(in_tok=121,out_tok=58,think_tok=16))
            if arm == "flash":
                # Existing sessions stay pinned to their provider. Seed that
                # session normally before exercising the inbound reply.
                from continuity_fixture import invoke
                out = await g.submit(invoke(subject,preferred_backend="deepseek"))
                self.assertTrue(out.usable)
                self.assertEqual(out.receipt.provider,"deepseek")
            for provider in g.providers.values():
                provider.respond = model
            async with Host(g,self.native) as host:
                dm = Paired(host,self.store,self.start, route=lambda _:((subject,),()),
                            synthetic_unified=True)
                token = self.post("Can you bring me up to date on the inlet?")
                self.assertEqual(await dm.poll(), token)
                job = j.get("reply",token).data
                # Two distinct simulated exchange instants, leaving the real limiter intact.
                now = self.time
                def fake_clock():
                    nonlocal now
                    now += 4
                    return now
                self.store.clock = fake_clock
                effects = []
                submit = slack_gate.Exchange.submit
                def wire(ex, packet):
                    self.assertFalse(ex.real)
                    effects.append(packet)
                    result = submit(ex,packet)
                    if arm == "lost":
                        raise OSError("synthetic receipt cut")
                    return result
                with patch.object(slack_gate.Exchange,"submit",wire):
                    result = await dm.respond()
                    if arm != "lost":
                        self.assertIsNone(await dm.respond())
                self.assertEqual(roles,[("monolith",subject,
                                         "deepseek" if arm=="flash" else "codex")])
                result_row = j.get("reply",token).data
                self.assertEqual(result_row["state"],result)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
                self.assertFalse(j.items("action"))
                outer = replay(self.control).get("cursor",slot(j,job["segment"]))
                if arm == "none":
                    self.assertEqual((result,effects,self.count(),outer),("no_reply",[],0,None))
                elif arm == "lost":
                    self.assertEqual((result,len(effects),self.count()),("unknown",1,1))
                    self.assertEqual(outer.data["states"],["unknown","reserved"])
                    self.assertTrue(dm.outbound.blocked)
                elif arm == "edited":
                    self.assertEqual((result,effects,self.count(),outer),("failed",[],0,None))
                else:
                    self.assertEqual((result,len(effects),self.count()),("simulated",2,2))
                    self.assertEqual([e["body"] for e in effects],list(parts))
                    self.assertEqual((effects[0]["instance"],effects[0]["incoming"]),
                                     (token,job["incoming"]))
                    self.assertIsNone(effects[1]["incoming"])
                    self.assertEqual(outer.data["states"],["confirmed","confirmed"])
                    from pisces_h01.continuity.feedback import read
                    from continuity_fixture import invoke
                    streams = read(j,g.grant,invoke(subject))
                    self.assertEqual([p["text"] for p in streams[0][0]["parts"]],list(parts))
        self.drive(run, calls=12, paired_dm=True, reply_parts=2, policy_version=MIXED,
            scheduling=Scheduling(shared_mind=True,image_cognition=True),
            extra=(Provider(companion(11 if arm=="flash" else 6,"synthetic")),),
            options=dict(workspace=True))

    def test_terra_one_call_two_parts(self): self.scenario("terra")
    def test_flash_one_call_two_parts(self): self.scenario("flash")
    def test_no_reply_has_no_exchange(self): self.scenario("none")
    def test_lost_first_receipt_suppresses_part_two(self):
        with self.assertLogs("headlong_slack.outbound",level="ERROR") as captured:
            self.scenario("lost")
        record,=captured.records
        self.assertEqual(record.msg,"chat_postMessage failed for %s")
        self.assertIsInstance(record.exc_info[1],OSError)
        self.assertEqual(str(record.exc_info[1]),"synthetic receipt cut")
    def test_changed_conversation_suppresses_send(self): self.scenario("edited")
