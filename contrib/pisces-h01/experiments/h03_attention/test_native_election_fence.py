"""Native trial through Gateway admission and exact source-version commit."""
import asyncio
import json
from dataclasses import replace

from journal_election import JournalElection
from journal_election_fence import NativeElectionFence
from native_sources import snapshot
from nominations import Nominations, Proposal
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from test_native_sources import AsyncCase, Scheduling, invoke, message

FINAL="\x60\x60\x60bash\nFINAL='Observed local fixture.'\n\x60\x60\x60"


class AgainstRace(AsyncCase):
    def run_race(self, condition):
        async def respond(*_):
            return FINAL

        async def scenario(j, tid, gate, provider):
            original=message(tid,1,"Instrument measured three.")
            alternate=message(tid,2,"Independent gauge measured six.")
            ids=[await gate.inbox.receive(o) for o in (original,alternate)]
            board=Nominations({"gauge":"perception"})
            bridge=JournalElection(j)
            fence=NativeElectionFence(bridge)
            def publish(gen,index):
                root,source=next(iter(snapshot(j,[ids[index]]).items()))
                board.update("gauge",gen,(Proposal("gauge",((root,source.revision,
                                  {"input":source.input_id}),),1),))
                return bridge.publish(board,gen,[ids[index]])

            first=publish(1,0)
            after_send=asyncio.Event()
            resume=asyncio.Event()
            stages=[]
            async def paused(packet,activity):
                raw=activity.sending()
                rendered=json.loads(raw["messages"][-1]["content"].split("\n",1)[1])
                self.assertEqual(rendered["image_workspace"][0]["body"]["generation"],1)
                if condition=="after_presentation":
                    await activity.present(packet.envelope["payload_hash"])
                    stages.append("presentation_before_edit")
                after_send.set()
                await asyncio.wait_for(resume.wait(),4)
                if condition=="before_wire":
                    with self.assertRaisesRegex(Rejected,"stale_before_dispatch"):
                        activity.sending()
                    stages.append("wire_refused")
                elif condition in ("before_present","new_generation"):
                    with self.assertRaisesRegex(Rejected,"stale_common_election"):
                        await activity.present(packet.envelope["payload_hash"])
                    stages.append("presentation_refused")
                else:
                    return bound_receipt(packet,"completed",effective=packet.envelope["effort"],
                                          activity=uuid4(),response=FINAL,usage={"in_tok":20,"out_tok":10})
                return bound_receipt(packet,"rejected",reason="changed_before_send",calls=0,
                                      activity=None,usage=None)

            with fence.install(gate):
                preceding=await gate.submit(invoke(tid))
                self.assertTrue(preceding.usable)
                provider.run=paused
                pending=asyncio.create_task(gate.submit(invoke(tid)))
                await asyncio.wait_for(after_send.wait(),4)
                try:
                    if condition=="new_generation":
                        second=publish(2,1)
                        self.assertNotEqual(first,second)
                    else:
                        self.assertEqual(original.effects,())
                        await gate.inbox.receive(replace(original,revision=2,phase="edited",
                                                         content="Calibration invalidates three."))
                finally:
                    resume.set()
                outcome=await asyncio.wait_for(pending,4)
            self.assertFalse(outcome.usable)
            self.assertEqual(len(stages),1)
            signed=replay(self.control)
            terminal=signed.get("unit",outcome.id,required=True).data
            old=signed.get("unit",preceding.id,required=True).data
            self.assertIsNotNone(old["presented"])
            self.assertNotEqual(old["request"],terminal["request"])
            self.assertFalse(j.items("action"))
            self.assertFalse(j.items("reply"))
            present=[signed.detail(e)["facts"]["request"] for e in signed.order
                     if signed.events[e]["kind"]=="input.presented"]
            if condition=="after_presentation":
                self.assertEqual(present,[preceding.id,outcome.id])
                self.assertIsNotNone(terminal["presented"])
            else:
                self.assertEqual(present,[preceding.id])
                self.assertIsNone(terminal.get("presented"))
                self.assertEqual(terminal["state"],"rejected")
                self.assertEqual(terminal["receipt"]["calls"],0)
            self.assertEqual(signed.checksum(),j.checksum())
        self.drive(scenario,respond=respond,calls=8,receive=1024,
                   scheduling=Scheduling(image_cognition=True),options={"workspace":True})

    def test_prior_owner_election_does_not_cross_a_fresh_owner_epoch(self):
        from pisces_h01.continuity.journal import Journal
        seen=[]
        async def model(packet,_activity,wire):
            frame=json.loads(wire["messages"][-1]["content"].split("\n",1)[1])
            seen.append((packet.envelope["epoch"],frame.get("image_workspace")))
            return FINAL
        async def lifetime():
            journal=Journal(self.control)
            options=dict(respond=model,calls=6,receive=1024,
                         scheduling=Scheduling(image_cognition=True),options={"workspace":True})
            async with self.env(journal=journal,**options) as (j,tid,gate,_):
                input_id=await gate.inbox.receive(message(tid,1,"Original shared measurement."))
                root,source=next(iter(snapshot(j,[input_id]).items()))
                board=Nominations({"gauge":"perception"})
                def publish(bridge,generation):
                    board.update("gauge",generation,(Proposal("gauge",((root,source.revision,
                                               {"input":input_id}),),1),))
                    return bridge.publish(board,generation,[input_id])
                bridge=JournalElection(j)
                first=publish(bridge,1)
                with NativeElectionFence(bridge).install(gate):
                    self.assertTrue((await gate.submit(invoke(tid))).usable)
            async with self.env(journal=journal,**options) as (j,_,gate,_):
                bridge=JournalElection(j)
                with NativeElectionFence(bridge).install(gate):
                    self.assertTrue((await gate.submit(invoke(tid))).usable)
                    second=publish(bridge,2)
                    self.assertNotEqual(first,second)
                    self.assertTrue((await gate.submit(invoke(tid))).usable)
            self.assertEqual([v[1][0]["body"]["generation"] if v[1] else None for v in seen],
                             [1,None,2])
            self.assertNotEqual(seen[0][0],seen[1][0])
            self.assertEqual(seen[1][0],seen[2][0])
        asyncio.run(lifetime())

    def test_unlabeled_edit_after_compile_refuses_wire(self):
        self.run_race("before_wire")

    def test_unlabeled_edit_after_precheck_refuses_native_receipt(self):
        self.run_race("before_present")

    def test_superseded_generation_refuses_native_receipt(self):
        self.run_race("new_generation")

    def test_edit_after_receipt_preserves_historical_presentation_but_revokes_use(self):
        self.run_race("after_presentation")
