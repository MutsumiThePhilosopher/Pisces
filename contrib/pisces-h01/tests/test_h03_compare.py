"""Matched native reading task. Only model output and Slack are simulated."""
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_managed_direct as base
from test_managed_native import bash
from test_workspace import continuity


class Matched(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_terra_shared(self): self.exercise("codex",False)
    def test_terra_unified(self): self.exercise("codex",True)
    def test_flash_shared(self): self.exercise("deepseek",False)
    def test_flash_unified(self): self.exercise("deepseek",True)

    def exercise(self,backend,unified):
        question="Which inlet is marked?"
        note="The index marks the west inlet."
        observation="The light is blue."
        (self.native.work/"catalogue").write_text(observation)
        async def run(j,t,g,terra):
            ts=Threads(j)
            ts.revise(t,1,dict(topic="Tidal lights",note=note))
            # Seed only the existing synthetic session binding. No provider request.
            g.sessions.bind(invoke(t,preferred_backend=backend))
            trace=[]
            focus=[]
            received=[]
            async def model(packet,activity,wire):
                e=packet.envelope
                role=e["role"]
                trace.append((role,e["provider"]))
                if role=="recap":
                    return canonical(dict(summary="Read the index.",themes=[],step_ids=[]))
                if role=="notes":
                    return "They asked about the inlet."
                data=continuity(wire)
                if role=="monolith":
                    focus.append((e["thread"],e["segment"],e["session"],e["generation"]))
                    self.assertEqual((e["thread"],e["provider"]),(t,backend))
                    self.assertIn(note,canonical(data["focus"]))
                    if len(focus)==1:
                        return bash("cat catalogue")
                    self.assertIn(observation,canonical(wire["messages"]))
                if role=="responder" or unified and len(focus)==2:
                    self.assertEqual(role,"monolith" if unified else "responder")
                    self.assertIn(question,canonical(data["deltas"]))
                    item,=data["shared_working_memory"]
                    answer=item["material"]["note"]
                    self.assertEqual(answer,note)
                    return bash(literal("reply",answer)) if unified else answer
                item,=data["paired_feedback"]["recent"]
                part,=item["parts"]
                self.assertEqual((part["state"],part["text"]),("simulated",note))
                self.assertTrue(part["receipt"])
                return bash("printf %s 'blue' > colour\nFINAL='Return to the next entry.'")
            # The gateway correctly records an adapter exception as an
            # unknown result. Preserve the original assertion for diagnostics.
            failures=[]
            async def checked_model(*args):
                try:
                    return await model(*args)
                except Exception as exc:
                    failures.append(exc)
                    raise
            for provider in g.providers.values():
                provider.respond=checked_model
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                execute=host.broker.execute
                async def after_lookup(*args,**kwargs):
                    result=await execute(*args,**kwargs)
                    if not received:
                        received.append(self.post(question))
                    return result
                host.broker.execute=after_lookup
                # Queue the same incoming post after the lookup. Return the
                # tool result to the shell before running the independent
                # reply; its latency must not consume the tool watchdog.
                submit=g.submit
                async def before_continuation(invocation):
                    if invocation.role=="monolith" and len(focus)==1:
                        self.assertEqual(len(received),1)
                        self.assertIn(observation,canonical(invocation.native["messages"]))
                        await dm.poll()
                        if not unified:
                            await dm.respond()
                    return await submit(invocation)
                g.submit=before_continuation
                stretch=await host.step(t)
                if failures:
                    raise failures[0]
                self.assertEqual(stretch.finish,"local_final",(trace,stretch.errors))
                ticket,=received
                reply=j.get("reply",ticket).data
                self.assertEqual(reply["state"],"simulated")
                author=j.get("unit",reply["unit"]).data
                self.assertEqual((author["role"],author["provider"]),
                                 ("monolith",backend) if unified else ("responder","codex"))
                self.assertLessEqual(reply["received"],author["presented"])
                self.assertLessEqual(author["presented"],reply["ended"])
                self.assertEqual(sum(role=="responder" for role,_ in trace),int(not unified))
                self.assertEqual(len(set(focus)),1)
                self.assertEqual(len(self.native.rows("reply_claim")),1)
                self.assertEqual(self.count(),1)
                self.assertEqual((self.native.work/"colour").read_text(),"blue")
                self.assertFalse(any(op=="chat.postMessage" for op,_ in self.web.calls))
                if os.getenv("H01_EVIDENCE"):
                    meters=[u.data["receipt"]["usage"] for u in j.items("unit").values()
                            if u.data["grant"]==g.grant.id]
                    self.assertEqual(len(meters),len(trace))
                    cached=sum(m["cached"] for m in meters) if all("cached" in m for m in meters) else None
                    report=dict(mode="unified" if unified else "shared",backend=backend,
                        simulated=True,calls=trace,ack_ms=reply["ended"]-reply["received"],
                        author_presented_ms=author["presented"]-reply["received"],
                        author_to_ack_ms=reply["ended"]-author["presented"],
                        fixture_input=sum(m["in_tok"] for m in meters),fixture_cached=cached,
                        answer_matches=True,resumed=True,claims=len(self.native.rows("reply_claim")),
                        confirmed=self.count())
                    (Path(os.environ["H01_EVIDENCE"])/f"h03-match-{backend}-{int(unified)}.json").write_text(
                        json.dumps(report,sort_keys=True,indent=2)+"\n")
        self.drive(run,calls=12,paired_dm=True,policy_version=MIXED,
            scheduling=Scheduling(shared_mind=True,unified_agency=unified,image_cognition=True),
            extra=(Provider(companion(6,"synthetic")),),options=dict(workspace=True),duration=240000)
