"""Previously saved intent is a current-source nomination, never invented from title."""
import asyncio
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_workspace import continuity


def opts():
    return dict(calls=10,receive=1024,
                extra=(Provider(Backend("deepseek","deepseek-flash","text",4,("synthetic",),max_output=1024)),),
                scheduling=Scheduling(image_cognition=True,image_recall=False),
                options=dict(workspace=True,common_attention=True))


class CommonIntention(AsyncCase):
    def test_explicit_saved_scope_question_next_action_present_on_fresh_owner(self):
        async def run():
            first_opts=opts()
            async with self.env(**first_opts) as (j,_,g,p):
                ts=Threads(j)
                t=ts.open("Cognition paper")
                saved={"goal":"Compare competing mechanisms of attention",
                       "next_action":"Find the evidence on the next page",
                       "questions":["Did the study distinguish recall and attention?"],
                       "position":"Section 3, page 18"}
                # Explicit trusted source fixture. No inferred/model-authored intent.
                ref=ts.revise(t,1,saved)
                incidental=ts.open("Another document",delta={"position":"Page 8","note":"A description only"})
                collected=([],"normal",8,8000,[],0)
                with patch.object(g.compiler.workspace,"_collect",return_value=collected):
                    before=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertTrue(before.usable)
                old_focus=continuity(p.calls[-1][1])["focus"]
                self.assertEqual(old_focus["goal"],saved["goal"])
                self.assertEqual(old_focus["workset"]["material"]["questions"],saved["questions"])
                old_epoch=j.epoch
            async with self.env(journal=Journal(self.control),**opts()) as (j,_,g,p):
                self.assertGreater(j.epoch,old_epoch)
                self.assertEqual(Threads(j).get(t)[1].ref,ref)
                with patch.object(g.compiler.workspace,"_collect",return_value=collected):
                    outcome=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertTrue(outcome.usable)
                packet,wire=p.calls[-1]
                data=continuity(wire)
                self.assertEqual(data["focus"]["goal"],saved["goal"])
                self.assertEqual(data["focus"]["next_action"],saved["next_action"])
                self.assertEqual(data["focus"]["workset"]["material"]["position"],saved["position"])
                # Old common board only nominates an explicit continuations list,
                # even though these actual fields are already retained in focus.
                cards=[x for x in data.get("image_workspace",[]) if x["kind"]=="continuation"]
                self.assertEqual(len(cards),1)
                card,=cards
                for name,value in saved.items():
                    self.assertEqual(card["body"][name],value)
                self.assertEqual(card["body"]["topic"],"Cognition paper")
                self.assertFalse("Page 8" in canonical(data["image_workspace"]))
                self.assertIn(ref,card["body"]["source_refs"])
                board=j.get("cursor","board")
                part,=[x for x in packet.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(part["common_board"],board.ref)
                self.assertEqual(len([x for x in j.detail(board.ref)["facts"]["ranked"]
                                      if x["kind"]=="common_continuation" and x["source"]==ref]),1)
                self.assertFalse(j.items("action") or g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        asyncio.run(asyncio.wait_for(run(),90))

    def test_grounded_idle_reflection_enters_same_board_and_resumes_after_interrupt(self):
        from types import SimpleNamespace
        from continuity_fixture import message
        from pisces_h01.continuity.cognitiond import Cognition
        from pisces_h01.continuity.journal import uuid4
        from pisces_h01.continuity.ledger import bound_receipt
        from test_background_recovery import setup,seal
        async def run(j,t,g,p):
            setup(j,t)
            ts=Threads(j)
            # Existing persisted explicit material, no generated intention.
            saved={"goal":"Compare tides","next_action":"Inspect next reading",
                   "questions":["Does the surge change the prediction?"]}
            ts.revise(t,ts.get(t)[0].version,saved)
            arrived=asyncio.Event()
            async def provider(pkt,activity,q):
                if len(p.calls)==1:
                    await arrived.wait()
                    return bound_receipt(pkt,"cancelled",activity=uuid4(),usage=None)
                return "Read the next observation."
            p.respond=provider
            results=[]
            async def step(tid):
                outcome=await g.submit(invoke(tid,preferred_backend="codex"))
                results.append(outcome)
                return SimpleNamespace(id=seal(j,tid,"closed"),finish="local_final" if outcome.usable else "stale",units=[outcome.id])
            cog=Cognition(SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event()))
            collected=([],"normal",8,8000,[],0)
            with patch.object(g.compiler.workspace,"_collect",return_value=collected):
                await cog.opportunity()
                await asyncio.wait_for(p.started.wait(),10)
                packet,wire=p.calls[-1]
                live_row,live,_=g.image_cognition._idle_state()
                board=j.get("cursor","board")
                data=continuity(wire)
                # Interrupt before asserting presentation so failed tests release fake provider.
                fresh=message(t,2,"A surge changes the near-term observation.")
                try:
                    await g.inbox.receive(fresh)
                    await cog.route(fresh.id,j.get("inbox",fresh.id,required=True))
                finally:
                    arrived.set()
                await cog.foreground
                await cog.finish()
                self.assertFalse(results[0].usable)
                self.assertEqual(len(p.interrupts),1)
                self.assertFalse(g.image_cognition._idle_state()[1]["active"])
                self.assertEqual([d.thread for d in g.image_cognition._idle_state()[2].deferred],[t])
                self.assertEqual(Threads(j).get(t)[0].data["state"],"runnable")
                reflect,=[c for c in data["image_workspace"] if c["kind"]=="reflect"]
                self.assertEqual(reflect["body"]["kind"],live["active"]["kind"])
                self.assertEqual(packet.manifest["background_plan"],dict(ref=live_row.ref,sources=live["active"]["refs"]))
                part,=[x for x in packet.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(part["common_board"],board.ref)
                await cog.opportunity()
                await cog.foreground
                await cog.finish()
                self.assertTrue(results[1].usable)
                next_packet,next_wire=p.calls[-1]
                next_data=continuity(next_wire)
                self.assertEqual(next_data["focus"]["next_action"],saved["next_action"])
                self.assertTrue(any(fresh.content[:20] in c["body"].get("content","")
                                    for c in next_data["image_workspace"] if c["kind"]=="observation"))
                self.assertFalse(g.image_cognition._idle_state()[2].deferred)
                self.assertFalse(j.items("action") or g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,rounds=3,**opts())

    def test_source_revised_during_reflection_blocks_use_and_defer(self):
        from test_background_recovery import setup,seal
        async def run(j,t,g,p):
            source,_=setup(j,t)
            await g.compiler.workspace.update()
            self.assertEqual(g.image_cognition.idle(),t)
            _,plan,_=g.image_cognition._idle_state()
            async def replace_input(pkt,*_):
                self.assertEqual(pkt.manifest["background_plan"]["sources"],plan["active"]["refs"])
                ts=Threads(j)
                ts.revise(source,ts.get(source)[0].version,{"note":"First observation withdrawn."})
                return "Continue the old plan."
            p.respond=replace_input
            collected=([],"normal",8,8000,[],0)
            with patch.object(g.compiler.workspace,"_collect",return_value=collected):
                out=await g.submit(invoke(t,preferred_backend="codex"))
            self.assertEqual(out.state,"completed")
            self.assertFalse(out.usable)
            s=seal(j,t,"closed")
            g.image_cognition.settle_idle(t,j.get("service",s).ref,interrupted=True,
                                         modified=False,completed=False)
            self.assertFalse(g.image_cognition._idle_state()[1]["active"])
            self.assertFalse(g.image_cognition._idle_state()[2].deferred)
            self.assertFalse(j.items("action") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**opts())

    def test_idle_candidate_does_not_activate_under_board_pressure_then_runs_once(self):
        from types import SimpleNamespace
        from continuity_fixture import message
        from pisces_h01.continuity.cognitiond import Cognition
        from test_background_recovery import setup,seal
        async def run(j,t,g,p):
            other,_=setup(j,t)
            # Sensor targets unrelated dormant thread; signed source visibility is independent.
            signal=message(other,9,"Interrupting outside event")
            await g.inbox.receive(signal)
            calls=[]
            async def step(tid):
                calls.append(tid)
                out=await g.submit(invoke(tid,preferred_backend="codex"))
                return SimpleNamespace(id=seal(j,tid,"closed"),finish="local_final",units=[out.id])
            cog=Cognition(SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event()))
            cap=1
            def collect(*_): return [],"normal",cap,8000,[],0
            with patch.object(g.compiler.workspace,"_collect",side_effect=collect):
                await cog.opportunity()
                if cog.foreground:
                    await cog.foreground
                    await cog.finish()
                self.assertEqual(calls,[])
                self.assertFalse(g.image_cognition._idle_state()[1].get("active"))
                self.assertEqual(Threads(j).get(t)[0].data["state"],"dormant")
                # A newer capacity permits plan; no synthetic clock advancement necessary.
                cap=8
                cog.next_open=0  # ordinary no-work pacing, not authority
                await cog.opportunity()
                self.assertIsNotNone(cog.foreground)
                await cog.foreground
                await cog.finish()
                self.assertEqual(calls,[t])
                self.assertEqual(len(p.calls),1)
                self.assertIn("background_plan",p.calls[0][0].manifest)
                self.assertFalse(j.items("action") or g.ledger.pending())
        self.drive(run,rounds=3,**opts())

    def test_pending_preview_does_not_block_ordinary_work_or_survive_source_change(self):
        from types import SimpleNamespace
        from continuity_fixture import message
        from pisces_h01.continuity.cognitiond import Cognition
        from test_background_recovery import setup,seal
        async def run(j,t,g,p):
            source,_=setup(j,t)
            ts=Threads(j)
            signal=message(source,9,"Interrupting outside event")
            await g.inbox.receive(signal)
            calls=[]
            async def step(tid):
                calls.append(tid)
                out=await g.submit(invoke(tid,preferred_backend="codex"))
                return SimpleNamespace(id=seal(j,tid,"closed"),finish="local_final",units=[out.id])
            cog=Cognition(SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event()))
            cap=1
            def collect(*_): return [],"normal",cap,8000,[],0
            with patch.object(g.compiler.workspace,"_collect",side_effect=collect):
                await cog.opportunity()
                self.assertIsNone(cog.foreground)
                other=ts.open("Independent ordinary work")
                await cog.opportunity()
                await cog.foreground
                await cog.finish()
                self.assertEqual(calls,[other]); self.assertEqual(len(p.calls),1)
                ts.transition(other,ts.get(other)[0].version,"dormant","quiet")
                ts.revise(source,ts.get(source)[0].version,{"note":"First observation withdrawn."})
                cap=8
                cog.next_open=0
                await cog.opportunity()
                self.assertIsNone(cog.foreground)
                self.assertFalse(g.image_cognition._idle_state()[1].get("active"))
                self.assertEqual(ts.get(t)[0].data["state"],"dormant")
                self.assertEqual(len(p.calls),1)
                self.assertFalse(j.items("action") or g.ledger.pending())
        self.drive(run,rounds=3,**opts())

    def test_board_loss_after_activation_rejects_before_reserve(self):
        from types import SimpleNamespace
        from continuity_fixture import message
        from pisces_h01.codec import Rejected
        from pisces_h01.continuity.cognitiond import Cognition
        from test_background_recovery import setup,seal
        async def run(j,t,g,p):
            other,_=setup(j,t)
            cap=8
            def collect(*_): return [],"normal",cap,8000,[],0
            from pisces_h01.continuity.common_workspace import BackgroundNotSelected
            async def step(tid):
                nonlocal cap
                cap=1
                await g.inbox.receive(message(other,9,"An independent higher-ranked observation"))
                with self.assertRaisesRegex(BackgroundNotSelected,"background_not_selected"):
                    await g.submit(invoke(tid,preferred_backend="codex"))
                return SimpleNamespace(id=seal(j,tid,"closed"),finish="stale",units=[])
            cog=Cognition(SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event()))
            left=g.ledger.remaining()
            with patch.object(g.compiler.workspace,"_collect",side_effect=collect):
                await cog.opportunity()
                await cog.foreground
                await cog.finish()
            self.assertEqual(g.ledger.remaining(),left)
            self.assertFalse(p.calls or j.items("action") or g.ledger.pending())
            self.assertFalse(g.image_cognition._idle_state()[1]["active"])
            self.assertEqual([x.thread for x in g.image_cognition._idle_state()[2].deferred],[t])
        self.drive(run,rounds=3,**opts())

    def test_board_loss_after_reservation_prevents_adapter_release(self):
        from continuity_fixture import message
        from test_background_recovery import setup,seal
        async def run(j,t,g,p):
            other,_=setup(j,t)
            await g.inbox.receive(message(other,9,"An independent higher-ranked observation"))
            cap=8
            def collect(*_): return [],"normal",cap,8000,[],0
            reserve=g.ledger.reserve
            def displace(*args,**kwargs):
                nonlocal cap
                result=reserve(*args,**kwargs)
                cap=1
                g.compiler.workspace.refresh()
                return result
            left=g.ledger.remaining()
            with patch.object(g.compiler.workspace,"_collect",side_effect=collect):
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle(),t)
                with patch.object(g.ledger,"reserve",side_effect=displace):
                    out=await g.submit(invoke(t,preferred_backend="codex"))
            self.assertFalse(out.usable)
            self.assertEqual(out.state,"rejected")
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(g.ledger.remaining(),left-1)  # Booked local permit is not refunded.
            self.assertEqual(len(j.items("unit")),1)
            self.assertFalse(j.get("unit",out.id).data.get("presented"))
            self.assertFalse(j.items("action"))
            s=seal(j,t,"closed")
            g.image_cognition.settle_idle(t,j.get("service",s).ref,interrupted=True,
                                         modified=False,completed=False)
            self.assertEqual([x.thread for x in g.image_cognition._idle_state()[2].deferred],[t])
        self.drive(run,**opts())

    def test_force_or_role_stop_after_preview_never_activates(self):
        from pisces_h01.codec import Rejected
        from test_background_recovery import setup
        for role in (None,"monolith"):
            with self.subTest(role=role):
                async def run(j,t,g,p):
                    setup(j,t)
                    with patch.object(g.compiler.workspace,"_collect",return_value=([],"normal",8,8000,[],0)):
                        await g.compiler.workspace.update()
                        g.controls.stop("force",role)
                        with self.assertRaisesRegex(Rejected,"not_permitted"):
                            g.image_cognition.idle()
                    self.assertEqual(Threads(j).get(t)[0].data["state"],"dormant")
                    self.assertFalse(g.image_cognition._idle_state()[1].get("active"))
                    self.assertFalse(p.calls or g.ledger.pending())
                self.drive(run,**opts())

    def test_previously_selected_unactivated_preview_can_reenter_after_displacement(self):
        from continuity_fixture import message
        from test_background_recovery import setup
        from pisces_h01.continuity.common_workspace import selected_reflection
        async def run(j,t,g,p):
            other,_=setup(j,t)
            cap=8
            def collect(*_): return [],"normal",cap,8000,[],0
            with patch.object(g.compiler.workspace,"_collect",side_effect=collect):
                await g.compiler.workspace.update()
                self.assertTrue(selected_reflection(g.compiler.workspace,t))
                ident=next(i for i in j.get("cursor","board").data["selected"]
                           if j.get("workspace",i).data["content"]["kind"]=="common_reflection")
                preview=j.get("workspace",ident)
                self.assertFalse(g.image_cognition._idle_state()[1].get("active"))
                cap=1
                await g.inbox.receive(message(other,9,"Unrelated high-priority observation"))
                await g.compiler.workspace.update()
                self.assertFalse(selected_reflection(g.compiler.workspace,t))
                self.assertIsNone(g.image_cognition.idle())
                cap=8
                await g.compiler.workspace.update()
                self.assertTrue(selected_reflection(g.compiler.workspace,t))
                self.assertEqual(j.get("workspace",ident).ref,preview.ref)
                self.assertEqual(j.get("workspace",ident).data["until"],preview.data["until"])
                self.assertEqual(g.image_cognition.idle(),t)
                out=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertTrue(out.usable)
                self.assertIn("background_plan",p.calls[-1][0].manifest)
                self.assertEqual(len(p.calls),1)
                self.assertFalse(j.items("action") or g.ledger.pending())
                from pisces_h01.continuity.workspace import seen
                from test_background_recovery import seal
                consumed=j.get("workspace",ident)
                self.assertNotEqual(consumed.ref,preview.ref)
                self.assertEqual(j.get("access",seen(t,ident)).data["ref"],consumed.ref)
                service=seal(j,t,"closed")
                g.image_cognition.settle_idle(t,j.get("service",service).ref,interrupted=False,
                                             modified=False,completed=True)
                await g.compiler.workspace.update()
                self.assertFalse(selected_reflection(g.compiler.workspace,t))
                self.assertIsNone(g.image_cognition.idle())
                self.assertEqual(len(p.calls),1)
        self.drive(run,**opts())
