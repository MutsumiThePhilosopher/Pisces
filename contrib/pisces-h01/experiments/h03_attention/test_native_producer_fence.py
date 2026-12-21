"""Native mutations across the synthetic wire, receipt and effect boundaries."""
from dataclasses import replace
import json

from journal_election_fence import NativeElectionFence
from native_producer_election import NativeProducers
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.threads import Threads
from test_native_sources import AsyncCase, Scheduling, invoke, message
from test_world import atom, define

FINAL="```bash\nFINAL='Observed local fixture.'\n```"


class NativeProducerFence(AsyncCase):
    def run_race(self,source,stage):
        seen=[]
        async def model(packet,_activity,wire):
            seen.append(json.loads(wire["messages"][-1]["content"].split("\n",1)[1]))
            return FINAL

        async def run(j,tid,gate,provider):
            threads=Threads(j)
            other=threads.open("Independent focus")
            threads.open("Private focus",delta={"continuations":["Do not show."]},domains=("private",))
            threads.revise(tid,1,{"continuations":["Compare pressure next."]})
            original=replace(message(tid,1,"Gauge report one."),threads=(tid,other))
            await gate.inbox.receive(original)
            world=gate.compiler.workspace
            prop=atom("reading","Gauge steady")
            with self.open() as w:
                define(w,"reading")
                report=w.report(prop,self.root,"local-gauge","independent observer",
                                source_class="document_claim")
            await world.update()
            await world.drain()
            adapter=NativeProducers(gate)
            decision=adapter.tick()
            self.assertEqual(adapter.tick(),decision)
            fence=NativeElectionFence(adapter)
            hit=[]
            async def wrapped(packet,activity):
                wire=activity.sending()
                frame=json.loads(wire["messages"][-1]["content"].split("\n",1)[1])
                self.assertEqual({c["kind"] for c in frame["image_workspace"]},
                                 {"native_observation","native_continuation","native_world"})
                self.assertTrue(fence.live(packet.envelope,packet.manifest))
                if stage=="after_present":
                    await activity.present(packet.envelope["payload_hash"])
                if source=="continuation":
                    _,work=threads.get(tid)
                    threads.revise(tid,work.version,{"continuations":["Pressure comparison done."]})
                elif source=="observation":
                    self.assertEqual(original.effects,())
                    await gate.inbox.receive(replace(original,revision=2,phase="edited",
                                                     content="Correct gauge report."))
                elif source.startswith("world"):
                    with self.open() as w:
                        w.contract([report],"Erroneous gauge")
                    if source=="world_dependency":
                        presented=next(part for part in packet.manifest["included"]
                                       if part["kind"]=="image_workspace")["refs"]
                        keys={key for row in j.items("workspace").values() if row.ref in presented
                              for key in row.data["dependencies"] if key.startswith("revision.")}
                        self.assertTrue(keys)
                        world.recheck(keys)
                    else:
                        await world.update()
                        await world.drain()
                    self.assertEqual(j.get("cursor",adapter.id).ref,decision)
                elif source=="generation":
                    threads.open("Independent work",delta={"continuations":["Another thought."]})
                    updated=adapter.tick()
                    self.assertNotEqual(decision,updated)
                    self.assertEqual(j.detail(updated)["facts"]["dirty"],["continuation"])
                self.assertFalse(fence.live(packet.envelope,packet.manifest))
                if stage=="send":
                    with self.assertRaisesRegex(Rejected,"stale_before_dispatch"):
                        activity.sending()
                elif stage=="present":
                    with self.assertRaisesRegex(Rejected,"stale_common_election"):
                        await activity.present(packet.envelope["payload_hash"])
                hit.append(source)
                if stage=="after_present":
                    return bound_receipt(packet,"completed",effective=packet.envelope["effort"],
                        activity=uuid4(),response=FINAL,usage={"in_tok":20,"out_tok":10})
                return bound_receipt(packet,"rejected",reason="changed_before_send",calls=0,
                                      activity=None,usage=None)
            # Keep provider assertions visible even when Gateway records a failure.
            failures=[]
            async def watched(*args):
                try:
                    return await wrapped(*args)
                except Exception as exc:
                    failures.append(exc)
                    raise
            with fence.install(gate):
                control=await gate.submit(invoke(tid))
                control_other=await gate.submit(invoke(other))
                self.assertTrue(control.usable and control_other.usable)
                a,b=({c["kind"]:c for c in f["image_workspace"]} for f in seen)
                self.assertEqual(set(a),{"native_observation","native_continuation","native_world"})
                self.assertEqual(set(b),{"native_observation","native_world"})
                for name in b:
                    self.assertEqual(a[name],b[name])
                self.assertEqual([f["focus"]["thread"] for f in seen],[tid,other])
                provider.run=watched
                outcome=await gate.submit(invoke(tid))
            if failures:
                raise failures[0]
            self.assertEqual(hit,[source])
            self.assertFalse(outcome.usable)
            signed=replay(self.control)
            self.assertEqual(signed.checksum(),j.checksum())
            prior=signed.get("unit",control.id,required=True).data
            terminal=signed.get("unit",outcome.id,required=True).data
            self.assertIsNotNone(prior["presented"])
            self.assertEqual(terminal.get("presented") is not None,stage=="after_present")
            self.assertFalse(j.items("action"))
            self.assertFalse(j.items("reply"))
        self.drive(run,respond=model,calls=8,receive=1024,
                   scheduling=Scheduling(image_cognition=True),options={"workspace":True})

    def test_workset_revision_refuses_second_send(self):
        self.run_race("continuation","send")

    def test_native_workspace_dependency_revision_refuses_receipt(self):
        self.run_race("world_dependency","present")

    def test_native_workspace_board_revision_refuses_receipt(self):
        self.run_race("world_board","present")

    def test_workset_revision_preserves_presentation_but_blocks_effect(self):
        self.run_race("continuation","after_present")

    def test_unlabeled_observation_fenced(self):
        self.run_race("observation","present")

    def test_old_generation_fenced_while_old_sources_remain_current(self):
        self.run_race("generation","present")
