"""A losing continuation remains eligible inside the same actual Gateway segment."""
import json
from dataclasses import replace

from continuity_fixture import AsyncCase, Provider, invoke, message
from pisces_h01.codec import key
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class ContinuationRetention(AsyncCase):
    def exercise(self, compile_only):
        async def run(j,_,g,p):
            threads=Threads(j)
            t=threads.open("A prior thought",delta={"continuations":["Remember the unsettled tide estimate."]})
            source=threads.get(t)[1].ref
            first=await g.submit(invoke(t))
            self.assertTrue(first.usable)
            pending=invoke(t)  # same segment across all following requests
            if compile_only:
                # Prior segment changes during compile, no provider receipt exists.
                frame=g.image_cognition.frame(pending,g.grant.backends[g.grant.primary],
                                              slots=3 if compile_only=="selected" else 0)
                if compile_only=="selected":
                    self.assertTrue(any(x["kind"]=="continuation" for x in frame["cards"]))
                else:
                    self.assertEqual(frame["cards"],[])
            presented=[]
            for n in range(6):
                for i in range(4):
                    await g.inbox.receive(message(t,n*10+i,"Fresh sensor variation"))
                out=await g.submit(pending)
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]
                data=json.loads(wire["messages"][-1]["content"].split("\n",1)[1])
                candidates=[card for card in data["image_workspace"] if card["kind"]=="continuation"]
                if candidates:
                    self.assertEqual(len(candidates),1)
                    self.assertEqual(candidates[0]["refs"],[source])
                    self.assertEqual(candidates[0]["body"]["last"],"Remember the unsettled tide estimate.")
                    presented.append(n)
                self.assertEqual(threads.get(t)[1].ref,source)  # no fixture rewrites thought
            self.assertEqual(len(presented),1,presented)
            self.assertGreater(presented[0],0)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(j.items("action") or g.ledger.pending())
        self.drive(run,calls=10,receive=1024,scheduling=Scheduling(image_cognition=True,image_recall=False),
                   options=dict(workspace=True))

    def test_lost_continuation_is_renominated_in_same_segment(self):
        self.exercise(False)

    def test_compile_without_presentation_does_not_consume_continuation(self):
        self.exercise(True)


    def test_selected_but_unpresented_frame_does_not_consume_continuation(self):
        self.exercise("selected")

    def test_revision_after_actual_presentation_retains_new_pending_source(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            t=ts.open("Prior thought",delta={"continuations":["Original continuation"]})
            old=ts.get(t)[1].ref
            self.assertTrue((await g.submit(invoke(t))).usable)
            pending=invoke(t)
            seen=[]
            async def revise(pkt,act,wire):
                data=json.loads(wire["messages"][-1]["content"].split("\n",1)[1])
                seen.extend(c["refs"] for c in data["image_workspace"] if c["kind"]=="continuation")
                if len(seen)==1:
                    ts.revise(t,ts.get(t)[0].version,{"continuations":["Corrected continuation"]})
                return "fixture response"
            p.respond=revise
            rejected=await g.submit(pending)
            self.assertFalse(rejected.usable)
            source=ts.get(t)[1].ref
            self.assertNotEqual(source,old)
            self.assertTrue((await g.submit(pending)).usable)
            self.assertTrue((await g.submit(pending)).usable)
            self.assertEqual(seen,[[old],[source]])
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,calls=6,receive=1024,scheduling=Scheduling(image_cognition=True,image_recall=False),
                   options=dict(workspace=True))

    def test_second_consumer_does_not_retire_first_consumers_losing_continuation(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            a=ts.open("First consumer",delta={"continuations":["Unfinished first thought"]})
            b=ts.open("Second consumer",delta={"note":"Independent other thought"})
            old=ts.get(a)[1].ref
            first=invoke(a,preferred_backend="codex")
            self.assertTrue((await g.submit(first)).usable)
            work=invoke(a,preferred_backend="codex")
            other=invoke(b,preferred_backend="deepseek")
            space=key("cognition-image",a,"monolith","synthetic")
            shared=[]
            for i in range(4):
                ident=await g.inbox.receive(replace(message(a,i,"Shared reading "+str(i)),threads=(a,b)))
                shared.append(j.get("inbox",ident,required=True).ref)
            self.assertTrue((await g.submit(work)).usable)
            state=j.get("cursor",space)
            self.assertTrue(state.data["deferred"])
            def cards(provider):
                return json.loads(provider.calls[-1][1]["messages"][-1]["content"].split("\n",1)[1])["image_workspace"]
            a_refs={x for c in cards(p) if c["kind"]=="observation" for x in c["refs"]}
            self.assertFalse(any(c["kind"]=="continuation" for c in cards(p)))
            peer=g.providers["deepseek"]
            self.assertTrue((await g.submit(other)).usable)
            b_cards=cards(peer)
            b_refs={x for c in b_cards if c["kind"]=="observation" for x in c["refs"]}
            self.assertTrue(a_refs & b_refs & set(shared))
            self.assertFalse(any(old in c["refs"] for c in b_cards))
            self.assertEqual(j.get("cursor",space),state)
            presented=[]
            for n in range(5):
                for i in range(4):
                    await g.inbox.receive(message(a,100+n*10+i,"Another fresh sample"))
                self.assertTrue((await g.submit(work)).usable)
                presented.extend(c["refs"] for c in cards(p) if c["kind"]=="continuation")
            self.assertEqual(presented,[[old]])
            self.assertEqual(j.get("cursor",space).data["deferred"],[])
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(j.items("action") or g.ledger.pending())
        backend=Backend("deepseek","deepseek-flash","text",3,("synthetic",),max_output=1024)
        self.drive(run,calls=14,receive=1024,extra=(Provider(backend),),
                   scheduling=Scheduling(image_cognition=True,image_recall=False),
                   options=dict(workspace=True))
