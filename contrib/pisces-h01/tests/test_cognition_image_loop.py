import json
from dataclasses import replace

from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity import cognition_motivation as motivation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class ImageLoop(AsyncCase):
    def test_two_backends_receive_same_signed_memory_and_have_separate_receipts(self):
        async def run(j, t, g, p):
            threads=Threads(j)
            src=threads.open("estuary salinity",delta={"note":"Estuary salinity was measured at dawn."})
            source=threads.get(src)[1].ref
            for index in range(2):
                work=threads.open("estuary salinity",delta={"goal":"Review estuary salinity"})
                out=await g.submit(invoke(work))
                self.assertEqual(out.state,"completed",out)
            for backend in ("codex","deepseek"):
                self.assertEqual(len(g.providers[backend].calls),1)
                packet, req=g.providers[backend].calls[0]
                view=json.loads(req["messages"][-1]["content"].split("\n",1)[-1])["image_workspace"]
                self.assertTrue(any(card["kind"]=="recall" and source in card["refs"] for card in view),view)
                manifests=[x for x in packet.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertIn(source,manifests[0]["refs"])
            observed=[j.detail(x)["facts"] for x in j.order
                      if j.events[x]["kind"]=="workspace.consumed" and
                      j.detail(x)["facts"].get("cognition_image")]
            self.assertEqual(len(observed),2)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        async def response(*_):
            return "```bash\nFINAL='Reviewed the observed source.'\n```"
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic",),max_output=1024)
        terra=Backend("codex","gpt-offline-terra","codex_ephemeral",4,("synthetic",),max_output=1024)
        self.drive(run,respond=response,calls=8,receive=1024,profile=terra,
                   extra=(Provider(flash,response),),
                   scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_signed_rivals_motivate_probe_then_resume_same_interrupted_thread(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            a=threads.open("estuary A",delta={"note":"Salinity tracks the tide."})
            b=threads.open("estuary B",delta={"note":"Salinity tracks only runoff."})
            ar=threads.get(a)[1].ref
            br=threads.get(b)[1].ref
            claim=dict(cue="estuary",statement="Two mechanisms remain possible.",assessment="tentative",
                       supports=[ar,br],challenges=[])
            threads.revise(t,1,{"impression":claim},impression_refs=[ar,br])
            threads.transition(t,2,"dormant","prior budget spent")
            loop=g.image_cognition
            loop.register_probes((motivation.Hypothesis("a",.5,(ar,)),
                                  motivation.Hypothesis("b",.5,(br,))),
                (motivation.Probe("uninformative","synthetic",t,(("a",.5),("b",.5)),1,(ar,br)),
                 motivation.Probe("separate","synthetic",t,(("a",.9),("b",.1)),1,(ar,br))))
            self.assertEqual(loop.idle(),t)
            _, state,_=loop._idle_state()
            self.assertEqual(state["active"]["id"],"separate")
            from pisces_h01.continuity.journal import change, uuid4
            service=uuid4()
            intermediate=j.emit("runtime.clock",[change("service",service,None,
                    dict(owner=j.epoch,thread=t,state="yield"))],[threads.get(t)[1].ref])
            loop.settle_idle(t,intermediate,interrupted=True,modified=False,completed=False)
            self.assertEqual(threads.get(t)[0].data["state"],"dormant")
            self.assertEqual(loop.idle(),t)
            _, state,_=loop._idle_state()
            self.assertEqual(state["active"]["kind"],"resume")
            self.assertEqual(threads.get(t)[1].data["material"]["impression"],claim)
            self.assertFalse(p.calls)
        self.drive(run,calls=8,scheduling=Scheduling(image_cognition=True))

    def test_opt_out_retains_legacy_shape_and_route(self):
        async def run(j,t,g,p):
            self.assertIsNone(g.image_cognition)
            with self.assertRaisesRegex(Rejected,"compute_route_owner"):
                await g.submit(replace(invoke(t),preferred_backend="codex"))
            self.assertFalse(p.calls)
        self.drive(run)

    def test_external_replacement_is_rejected_before_dispatch(self):
        async def run(j,t,g,p):
            p.external=True
            with self.assertRaisesRegex(Rejected,"image_cognition_offline"):
                await g.submit(invoke(t))
            self.assertFalse(p.calls)
            self.assertFalse(j.items("unit"))
        self.drive(run,scheduling=Scheduling(image_cognition=True))

    def test_actual_idle_scheduler_advances_only_grounded_dormant_work(self):
        import asyncio
        from types import SimpleNamespace
        from pisces_h01.continuity.cognitiond import Cognition

        async def run(j,t,g,p):
            threads=Threads(j)
            threads.transition(t,1,"dormant","first pass yielded")
            sessions=[]
            async def step(tid):
                sessions.append(tid)
            host=SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event())
            cog=Cognition(host)
            await cog.opportunity()
            self.assertIsNone(cog.foreground)
            self.assertFalse(sessions)
            older=threads.open("Old survey result",delta={"note":"A dawn reading."})
            other=threads.open("Later survey result",delta={"note":"An evening reading."})
            ar=threads.get(older)[1].ref
            br=threads.get(other)[1].ref
            threads.transition(older,1,"dormant","saved source")
            threads.transition(other,1,"dormant","saved source")
            threads.transition(t,2,"runnable","journal material update")
            claim=dict(cue="survey",statement="Both observations are retained.",assessment="tentative",
                       supports=[ar,br],challenges=[])
            threads.revise(t,3,{"impression":claim},impression_refs=[ar,br])
            threads.transition(t,4,"dormant","remember for a quiet period")
            cog.next_open=cog.controls.monotonic()
            await cog.opportunity()
            self.assertIsNotNone(cog.foreground)
            await cog.foreground
            self.assertEqual(sessions,[t])
            self.assertEqual(j.get("runtime",g.grant.id).data["subject"],t)
            self.assertEqual(threads.get(t)[1].data["material"]["impression"],claim)
            self.assertFalse(p.calls)
        self.drive(run,calls=8,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_scheduler_interrupt_settles_and_restarts_the_same_signed_workset(self):
        import asyncio
        from types import SimpleNamespace
        from pisces_h01.continuity.cognitiond import Cognition
        from pisces_h01.continuity.journal import change, uuid4

        async def run(j,t,g,p):
            threads=Threads(j)
            a=threads.open("First episode",delta={"note":"Water level was unmeasured."})
            b=threads.open("Another episode",delta={"note":"A direct measurement is pending."})
            refs=[threads.get(a)[1].ref,threads.get(b)[1].ref]
            for target in (a,b):
                threads.transition(target,1,"dormant","source saved")
            claim=dict(cue="water level",statement="Wait for a second observation.",
                       assessment="tentative",supports=refs,challenges=[])
            threads.revise(t,1,{"impression":claim},impression_refs=refs)
            threads.transition(t,2,"dormant","unfinished")
            visits=[]
            async def step(tid):
                service=uuid4()
                j.emit("runtime.clock",[change("service",service,None,
                       dict(owner=j.epoch,thread=tid,state="local_final"))],[threads.get(tid)[1].ref])
                visits.append(tid)
                return SimpleNamespace(id=service,finish="yield" if len(visits)==1 else "local_final",
                                       units=[])
            host=SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event())
            cog=Cognition(host)
            await cog.opportunity()
            await cog.foreground
            await cog.finish()
            self.assertEqual(threads.get(t)[0].data["state"],"dormant")
            _,_,stored=g.image_cognition._idle_state()
            self.assertEqual([p.thread for p in stored.deferred],[t])
            cog.next_open=cog.until_rest=cog.controls.monotonic()
            await cog.opportunity()
            await cog.foreground
            await cog.finish()
            self.assertEqual(visits,[t,t])
            self.assertEqual(threads.get(t)[1].data["material"]["impression"],claim)
            _,_,stored=g.image_cognition._idle_state()
            self.assertFalse(stored.deferred)
        self.drive(run,calls=8,rounds=2,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def _feedback_arm(self, variant):
        import os
        from shlex import quote
        from pisces_h01.codec import canonical
        from pisces_h01.continuity.native import Host
        from test_managed_native import bash

        async def run(j,t,g,p):
            threads=Threads(j)
            marker="estuary covariate larch"
            source_tid=threads.open(marker,delta={"note":marker+" shows that salinity tracked runoff."})
            source=threads.get(source_tid)[1].ref
            unrelated=threads.open("laundry invoice",delta={"note":"A receipt for detergent."})
            unshown=threads.get(unrelated)[1].ref
            subject=threads.open(marker,delta={"goal":"Review "+marker})
            before=threads.get(subject)[1]
            directive=dict(cue=marker,statement="Runoff covariate became the next test.",
                           assessment="tentative",
                           supports=[unshown if variant=="unseen" else source],challenges=[])
            delivered=[]
            unavailable=[]

            async def mock(pkt, activity, q):
                raw = pkt.raw.decode()
                if "bwrap: loopback: Failed to create NETLINK_ROUTE socket: Operation not permitted" in raw:
                    unavailable.append("native bwrap network namespace unavailable")
                    return bash("FINAL='Offline worker unavailable.'")
                if delivered:
                    return bash("FINAL='Offline trial stopped after the first attempt.'")
                data=json.loads(q["messages"][-1]["content"].split("\n",1)[-1])
                exposed=data["image_recall_citations"]["refs"]
                self.assertIn(source,exposed)
                self.assertNotIn(unshown,exposed)
                delivered.append(pkt.envelope["request"])
                if variant=="superseded":
                    threads.revise(source_tid,1,{"note":marker+" correction: runoff was unmeasured."})
                keep="printf %s "+quote(canonical({"impression":directive}))+" | continuity keep"
                if variant=="positive":
                    keep+="\n"+keep+" || :"
                return bash(keep+"\nFINAL='offline trial'")

            p.respond=mock
            async with Host(g,self.native) as host:
                result=await host.step(subject)
            if unavailable and os.getenv("H01_STRICT_NATIVE") != "1":
                self.skipTest(unavailable[0])
            self.assertEqual(len(delivered),1,result)
            after=threads.get(subject)[1]
            recalled=g.image_cognition._memory({"synthetic"},marker)
            if variant=="positive":
                self.assertEqual(after.version,before.version+1,result)
                self.assertEqual(after.data["material"]["impression"],directive)
                self.assertEqual(j.detail(after.ref)["facts"]["workspace_citations"],[source])
                self.assertTrue(any(hit["seed"]["ref"]==after.ref
                                    and hit["seed"]["kind"]=="impression" for hit in recalled))
            else:
                self.assertNotIn("impression",after.data["material"])
                self.assertFalse(any(hit["seed"]["ref"]==after.ref
                                     and hit["seed"]["kind"]=="impression" for hit in recalled))
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(run,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_feedback_uses_presented_recall_and_duplicate_keep_stages_once(self):
        self._feedback_arm("positive")

    def test_feedback_rejects_unseen_signed_ref(self):
        self._feedback_arm("unseen")

    def test_feedback_rejects_superseded_ref(self):
        self._feedback_arm("superseded")
