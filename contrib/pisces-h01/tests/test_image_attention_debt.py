"""Sustained synthetic competition through the actual H01 presentation journal."""
import asyncio
import json
import unittest

from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognition_attention import lane, select
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


def card(i,kind,priority,ref=None):
    return dict(id=i,kind=kind,priority=priority,scope=["synthetic"],refs=[ref or i],
                question=None,body={"text":i})


class FixedSeat(unittest.TestCase):
    def test_presented_fact_can_rebuild_but_cannot_claim_wait_for_a_fresh_one(self):
        old=card("old","belief",.72)
        other=card("new","prediction_confirmation",.71)
        sensor=card("arrival","observation",.95)
        def board(*items):
            return select({},items,trusted_refs={"old","new","arrival"},slots=1,bytes_budget=1400,
                          lane_age={lane(old):8},presented={"old"})
        self.assertIn(lane(old),board(old)["served"])
        self.assertNotIn(lane(old),board(old,sensor)["eligible"])
        self.assertEqual(board(old,sensor)["served"],[lane(sensor)])
        self.assertEqual(board(old,other,sensor)["served"],[lane(other)])
        self.assertEqual(board(old,other,sensor)["decisions"]["new"],"selected")

    def test_fresh_sensor_traffic_cannot_exclude_persistent_independent_lanes(self):
        low=[card(i,i,s) for i,s in (("continuation",.8),("belief",.72),
             ("recall",.64),("reflect",.49),("body",.1))]
        debt={}
        visited=set()
        for index in range(25):
            pressure=card("sensor"+str(index),"observation",.95)
            rows=[pressure,*low]
            e=select({},rows,trusted_refs={c["id"] for c in rows},slots=1,
                     bytes_budget=1400,lane_age=debt)
            debt={k:debt.get(k,0)+1 for k in e["eligible"] if k not in e["served"]}
            visited.update(e["served"])
        self.assertEqual(visited,{lane(x) for x in rows})

    def test_intrinsically_unfit_and_aliases_cannot_accumulate_distinct_priority(self):
        a=card("a","recall",.5)
        b=card("b","belief",.8)
        a["question"]=b["question"]="one atomic coalition"
        c=card("c","observation",.9)
        result=select({},[a,b,c],trusted_refs={"a","b","c"},slots=1,bytes_budget=900,
                      lane_age={lane(a):25,lane(b):25})
        self.assertEqual(result["eligible"],[lane(c)])
        self.assertEqual(result["served"],[lane(c)])


class NativeJournal(AsyncCase):
    def test_only_a_delivered_revision_gives_way_to_an_unseen_note(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            cue="Pressure gauge"
            source=threads.open(cue,delta={"note":cue+" measurement A"})
            first=threads.get(source)[1].ref
            reader=threads.open(cue)
            profile=g.grant.backends[g.grant.primary]
            def preview(who):
                return g.image_cognition.frame(invoke(who),profile,slots=1)
            initial=preview(reader)
            self.assertIn(first,initial["recalls"])
            key=initial["fair"]["id"]
            self.assertIsNone(j.get("cursor",key))
            self.assertEqual(preview(reader)["fair"],initial["fair"])
            out=await g.submit(invoke(reader))
            self.assertTrue(out.usable)
            actual=j.get("cursor",key)
            self.assertEqual(actual.data["recents"],[first])
            self.assertIn(first,preview(reader)["recalls"])
            self.assertNotIn("recall:synthetic",preview(reader)["fair"]["eligible"])
            other=threads.open(cue)
            self.assertIn("recall:synthetic",preview(other)["fair"]["eligible"])
            second=threads.open(cue,delta={"note":cue+" independent measurement B"})
            fresh=threads.get(second)[1].ref
            self.assertIn(fresh,preview(reader)["recalls"])
            self.assertEqual(j.get("cursor",key),actual)
            threads.revise(source,1,dict(note=cue+" corrected measurement A"))
            revised=threads.get(source)[1].ref
            update=g.image_cognition.frame(invoke(reader),profile)
            self.assertIn(revised,update["recalls"])
            self.assertNotIn(first,update["recalls"])
            self.assertEqual(replay(self.control).get("cursor",key),actual)
        self.drive(run,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_acknowledged_frames_repay_wait_and_survive_replay_under_pressure(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            cue="Tidal shelf"
            prior=threads.open(cue,delta={"note":"Tidal shelf early measurements from prior work."})
            original=threads.get(prior)[1].ref
            target=threads.open(cue,delta={"continuations":["Estimate the tide after an interruption."]})
            frames=[]
            for turn in range(8):
                for n in range(4):
                    await g.inbox.receive(message(target,100*turn+n,"Fresh reading of the tide"))
                out=await g.submit(invoke(target))
                self.assertTrue(out.usable)
                pkt,req=p.calls[-1]
                view=json.loads(req["messages"][-1]["content"].split("\n",1)[1])
                picked=[c["kind"] for c in view["image_workspace"]]
                cert=next(c["fair"] for c in pkt.manifest["included"] if c["kind"]=="image_workspace")
                self.assertEqual(j.get("cursor",cert["id"]).data["request"],out.id)
                frames.append((picked,cert,view))
            self.assertTrue(all(xs[0]==["observation"]*3 for xs in frames[:3]),frames[:3])
            self.assertTrue(any("recall" in picked and original in json.dumps(view)
                                for picked,_,view in frames[3:]),[x[0] for x in frames])
            self.assertTrue(any("continuation" in picked for picked,_,_ in frames[3:]))
            fair=frames[-1][1]["id"]
            before=j.get("cursor",fair)
            profile=g.grant.backends[g.grant.primary]
            for _ in range(2):
                g.image_cognition.frame(invoke(target),profile)
            self.assertEqual(j.get("cursor",fair),before)
            g.image_cognition.receipt(p.calls[-1][0],out)
            self.assertEqual(j.get("cursor",fair),before)
            self.assertEqual(replay(self.control).get("cursor",fair),before)
            self.assertFalse(j.items("action"))
            count=len(p.calls)
            await g.control("stop","monolith")
            with self.assertRaises(Rejected):
                await g.submit(invoke(target))
            self.assertEqual(len(p.calls),count)
        self.drive(run,calls=12,receive=1024,scheduling=Scheduling(image_cognition=True),
                   options=dict(workspace=True))

    def test_identical_members_of_signed_input_batch_do_not_duplicate_or_abort(self):
        async def run(j,t,g,p):
            await g.inbox.ingest([message(t,k,"Unchanged sample") for k in range(4)])
            out=await g.submit(invoke(t))
            self.assertTrue(out.usable)
            cards=json.loads(p.calls[0][1]["messages"][-1]["content"].split("\n",1)[1])["image_workspace"]
            self.assertEqual(sum(c["kind"]=="observation" for c in cards),1)
        self.drive(run,scheduling=Scheduling(image_cognition=True))

    def test_fresh_owner_resumes_wait_without_reviving_revised_source(self):
        from pisces_h01.continuity.journal import Journal

        async def run():
            cfg=dict(calls=7,receive=1024,scheduling=Scheduling(image_cognition=True),
                     options=dict(workspace=True))
            async def pressure(g,thread,base):
                for n in range(4):
                    await g.inbox.receive(message(thread,base+n,"Fresh unrelated sensor activity"))
                out=await g.submit(invoke(thread))
                self.assertTrue(out.usable)
            async with self.env(**cfg) as (j,t,g,p):
                threads=Threads(j)
                topic="Tidal shelf"
                note="Tidal shelf old finding was NOT CURRENT."
                source=threads.open(topic,delta={"note":note})
                old=threads.get(source)[1].ref
                target=threads.open(topic,delta={"continuations":["Compare the corrected tide sample."]})
                for tick in range(4):
                    await pressure(g,target,100*tick)
                receipt=next(c for c in p.calls[-1][0].manifest["included"]
                             if c["kind"]=="image_workspace")
                fair=receipt["fair"]["id"]
                # Restore rather than infer already-served information from
                # having an identical card in a new compile.
                before=j.get("cursor",fair)
                self.assertGreater(j.epoch,0)
                previous_epoch=j.epoch
                previous_refs=len(j.order)
                threads.revise(source,1,{"note":"An unrelated corrected material sample."})
            # New Journal object, owner epoch, Gateway, provider and session.
            async with self.env(journal=Journal(self.control),**cfg) as (j,t,g,p):
                self.assertGreater(j.epoch,previous_epoch)
                self.assertGreater(len(j.order),previous_refs)
                self.assertEqual(j.get("cursor",fair),before)
                await pressure(g,target,900)
                req=p.calls[0][1]
                current=json.loads(req["messages"][-1]["content"].split("\n",1)[1])
                self.assertNotIn(old,json.dumps(current["image_workspace"]))
                self.assertNotIn(note,json.dumps(current["image_workspace"]))
                self.assertEqual(j.get("cursor",fair).data["request"],p.calls[0][0].envelope["request"])
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                self.assertFalse(j.items("action"))
        asyncio.run(asyncio.wait_for(run(),90))
