"""Native typed A read and real Gateway/DeepSeek synthetic wire B/A.
No native dispatcher, namespace bypass, live provider or real side effects.
"""
import asyncio
import json
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider, invoke, message
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.codec import Rejected, canonical, key
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import change,replay
from pisces_h01.continuity.native import Host,Launch,Slice
from pisces_h01.continuity.providers.deepseek import DeepSeek,HTTPResult
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.sessions import session_key
from pisces_h01.continuity.threads import Threads


class AsyncCommonParkedDraft(AsyncCase):
    def exercise(self, arm="known"):
        async def run(j,tid,g,p):
            h=Host(g,self.native)
            wire_entered=asyncio.Event();wire_release=asyncio.Event()
            class BarrierHTTP(HTTP):
                async def exchange(w,request_id,body,prof,options,fence,sent,feed):
                    # Hold B only, before actual synthetic wire, to test egress cut.
                    if len(w.calls)==1 and arm=="late_ack":
                        fence();w.calls.append(json.loads(body))
                        wire_entered.set()
                        await wire_release.wait()
                        await sent()
                        val=w.replies.pop(0)
                        for i in range(0,len(val),13):feed(val[i:i+13])
                        return HTTPResult(200)
                    if len(w.calls)==1 and arm in ("parent_ends","borrower_revision","force","drain","common_revoked"):
                        wire_entered.set()
                        await wire_release.wait()
                    return await super().exchange(request_id,body,prof,options,fence,sent,feed)
            probe=call("memory_read","parked_note",tag="parked_read")
            b=chat("A local inert draft.")
            if arm=="unknown":b=chat("unfinished",terminal=False,include=False)
            if arm=="forbidden_tool":b=chat(tools=[call("sandbox_job","printf synthetic",tag="bad_B")])
            # Unknown prevents third release. Pre-egress cuts consume no B wire,
            # so the second actual response is the resumed A output limit.
            responses=[chat(tools=[probe]),b,chat(finish="length")] if arm not in ("parent_ends","borrower_revision","force","drain","common_revoked","unselected","existing_session","session_race") else [chat(tools=[probe]),chat(finish="length")]
            http=BarrierHTTP(responses);g.providers["deepseek"]=DeepSeek(g.grant.backends["deepseek"],http)
            owner=Cognition(h,parked_side=True);h.authorize=owner.authorize
            observed=asyncio.Event();release=Event();loop=asyncio.get_running_loop()
            note=h.c.identity/"memories"/"parked_note.md";note.parent.mkdir(exist_ok=True);note.write_text("exclusive physically held A reading")
            actual_read=tools.read
            def held(*args,**kw):
                loop.call_soon_threadsafe(observed.set)
                if not release.wait(12):raise AssertionError("read barrier")
                return actual_read(*args,**kw)
            async def step(t):
                nonlocal borrower,incoming
                if arm!="unselected":
                    borrower=Threads(j).open("Independent second ordinary cognition",delta={"continuations":["B selected continuation"]})
                    incoming=await g.inbox.receive(message(borrower,1,"Independent B evidence"))
                    await g.inbox.project(owner.route)
                await g.inbox.receive(message(t,2,"A selected evidence"))
                await g.inbox.project(owner.route)
                launch=Launch(h,t,"monolith",None,(),());launch.run=h.n.append("shellm-run",source="monolith")
                j.emit("focus.acquired",[change("service",launch.segment,None,dict(owner=j.epoch,state="active",segment=launch.segment,thread=t,role="monolith",at=j.clock()))])
                base=replace(invoke(t),segment=launch.segment,sources=(launch.run,))
                first=await g.submit(base);self.assertTrue(first.usable,first.receipt.reason)
                launch.units.append(first.id);launch.latest["monolith"]=j.get("unit",first.id).data
                feedback=await tools.native_tools(launch,first,base)
                self.assertEqual(feedback["boundary"],"tool_observed" if arm!="force" else "tool_observed")
                follow=replace(base,sources=(launch.run,*launch.tool_refs),prior_jobs=tuple(launch.jobs))
                try:
                    final=await g.submit(follow);launch.units.append(final.id)
                    self.assertEqual(launch.truncate(j.get("unit",final.id).data)["boundary"],"output_limit")
                    finish=launch.finish
                except Rejected as exc:
                    self.assertIn(str(exc),("reconciliation_required","not_permitted","drain_before_admission"));finish="yield"
                sr=j.get("service",launch.segment)
                j.emit("focus.yielded",[change("service",launch.segment,sr,dict(sr.data,state="closed",run=launch.run,code=0,units=launch.units,jobs=launch.jobs,errors=[],reason=finish))],[sr.ref])
                return Slice(launch.segment,"monolith",t,launch.run,0,launch.units,[],launch.jobs,finish)
            borrower=incoming=None
            h.step=step
            with patch.object(tools,"read",side_effect=held) as reader, patch.object(g.compiler.workspace,"update",wraps=g.compiler.workspace.update) as election:
                await owner.opportunity();first_task=owner.foreground
                try:
                    await asyncio.wait_for(observed.wait(),8)
                    old,=j.items("action").values();self.assertEqual(old.data["capability"],"memory_read")
                    self.assertFalse(g.active or g.admitting or g.queue or g.ledger.pending())
                    rt=j.get("runtime",j.grant)
                    board_before=j.get("cursor","board",required=True).ref
                    elections_before=election.call_count
                    access_before={k:v.ref for k,v in j.items("access").items()}
                    if arm in ("unselected","existing_session","session_race"):
                        if arm=="unselected":
                            borrower=Threads(j).open("B lacks selected cards")
                            incoming=await g.inbox.receive(message(borrower,1,"Independent B evidence"))
                            await g.inbox.project(owner.route)
                        if arm=="existing_session":
                            g.sessions.bind(invoke(borrower))
                            existing=j.get("session",session_key(borrower,"monolith"),required=True).ref
                        if arm=="session_race":
                            original=g.submit_read_loan
                            async def raced(inv,loan):
                                g.sessions.bind(invoke(borrower))
                                return await original(inv,loan)
                            with patch.object(g,"submit_read_loan",side_effect=raced):
                                await owner.opportunity()
                                self.assertIsNotNone(owner.side_task)
                                from pisces_h01.continuity.parked_read import ReadLoanAdmissionDeclined
                                with self.assertRaisesRegex(ReadLoanAdmissionDeclined,"side_session_changed"):
                                    await owner.side_task
                                existing=j.get("session",session_key(borrower,"monolith"),required=True).ref
                                await owner.finish_side()
                        else:
                            await owner.opportunity()
                        self.assertIsNone(owner.side_task)
                        self.assertEqual(election.call_count,elections_before)
                        self.assertEqual(j.get("cursor","board").ref,board_before)
                        self.assertEqual(len(http.calls),1)
                        release.set()
                        await asyncio.wait_for(first_task,12)
                        await owner.finish()
                        self.assertEqual(reader.call_count,1)
                        self.assertEqual(len(http.calls),2)
                        self.assertFalse(g.ledger.pending())
                        if arm!="unselected":
                            self.assertEqual(j.get("session",session_key(borrower,"monolith"),required=True).ref,existing)
                            self.assertFalse(any(v.data.get("manifest",{}).get("side_draft") for v in j.items("unit").values()))
                        return
                    self.assertIn(incoming,[key for key,_ in g.inbox.relevant(borrower)])
                    await owner.opportunity()
                    self.assertIsNotNone(owner.side_task);self.assertIs(owner.foreground,first_task)
                    with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                        owner.authorize(borrower,"monolith")
                    if arm in ("parent_ends","borrower_revision","force","drain","common_revoked","late_ack"):
                        await asyncio.wait_for(wire_entered.wait(),8)
                        if arm in ("parent_ends","late_ack"):
                            release.set()
                            # Wait for physical worker flag, not journal completion.
                            while owner.side_loan.park.physical.is_set():await asyncio.sleep(.001)
                        elif arm=="borrower_revision":
                            t,_=Threads(j).get(borrower)
                            Threads(j).revise(borrower,t.version,{"open":["new revision"]})
                        elif arm=="common_revoked":
                            # No second board election: the old B card is stale
                            # even while its board ref remains signed.
                            await g.inbox.receive(replace(message(borrower,1,"Deleted B observation"),revision=2,phase="deleted"))
                            self.assertEqual(j.get("cursor","board").ref,board_before)
                        elif arm=="drain":await g.drain()
                        else:
                            await g.control("force")
                        wire_release.set()
                    side=await asyncio.wait_for(owner.side_task,12)
                    unit=j.get("unit",side.id,required=True).data
                    self.assertEqual(unit["thread"],borrower)
                    self.assertTrue(unit["manifest"]["side_draft"])
                    common,=[x for x in unit["manifest"]["included"] if x["kind"]=="image_workspace"]
                    self.assertEqual(common["common_board"],board_before)
                    self.assertEqual(unit["manifest"]["side_draft"]["common_board"],board_before)
                    self.assertEqual(j.get("cursor","board").ref,board_before)
                    self.assertEqual(election.call_count,elections_before)
                    self.assertEqual({k:v.ref for k,v in j.items("access").items()},access_before)
                    self.assertIsNone(j.get("cursor",key("image-compute-receipt",side.id)))
                    self.assertIsNone(g.providers["deepseek"].checkpoint(unit["session"]))
                    session=j.get("session",session_key(borrower,"monolith"),required=True)
                    self.assertEqual(session.data["status"],"cold")
                    self.assertFalse(side.usable)  # inert, never authorized for effects
                    self.assertEqual(j.get("runtime",j.grant).ref,rt.ref)
                    self.assertEqual(owner.current[0],tid)
                    self.assertIn(tid,owner.arbiter.weights)
                    if arm not in ("parent_ends","borrower_revision","force","drain","common_revoked","late_ack"):
                        self.assertEqual(j.get("action",old.data["id"]).ref,old.ref)
                        self.assertEqual(len(http.calls),2)
                        self.assertNotIn("tools",http.calls[1])
                        self.assertNotIn("exclusive physically held A reading",canonical(http.calls[1]))
                        self.assertIn("Independent B evidence",canonical(http.calls[1]))
                        self.assertNotIn("A selected evidence",canonical(http.calls[1]))
                        self.assertFalse(g.providers["codex"].calls)
                        self.assertIn(incoming,[key for key,_ in g.inbox.relevant(borrower)])
                        self.assertFalse(first_task.done())
                        with self.assertRaisesRegex(Rejected,"side_draft_no_effect"):
                            await h.broker.propose(side.id,h.n.append("shellm-run",source="monolith"),"printf harmless")
                        self.assertEqual(len(j.items("action")),1)
                        if arm=="known":
                            self.assertEqual(unit["accounting"],"known");self.assertEqual(unit["state"],"completed")
                            t,w=Threads(j).get(borrower)
                            with self.assertRaisesRegex(Rejected,"semantic_source"):
                                Threads(j).revise(borrower,t.version,{"note":"unsafe inert draft promotion"},unit=side.id)
                            self.assertEqual(Threads(j).get(borrower)[1].ref,w.ref)
                        if arm=="unknown":self.assertEqual(unit["state"],"unknown")
                        if arm=="forbidden_tool":self.assertEqual(unit["state"],"rejected")
                    elif arm=="late_ack":
                        self.assertEqual(unit["accounting"],"known")
                        self.assertEqual(unit["state"],"completed")
                        self.assertEqual(len(http.calls),2) # A continuation may queue, but cannot release before B
                    elif arm!="force":
                        self.assertEqual(unit["accounting"],"withdrawn")
                        self.assertEqual(len(http.calls),1)
                    else:
                        # A force may already have committed cancelling: do not
                        # refund that unit from zero wire alone.
                        self.assertEqual(len(http.calls),1)
                        self.assertIsNone(unit.get("presented"))
                        self.assertNotEqual(unit["accounting"],"withdrawn")
                    await owner.finish_side()
                    if arm not in ("parent_ends","late_ack","drain","force"):
                        await owner.opportunity() # cannot ask another B during same physical read
                        self.assertIsNone(owner.side_task)
                finally:
                    release.set();wire_release.set()
                if arm=="force":
                    try:await asyncio.wait_for(first_task,12)
                    except Rejected:pass
                    self.assertEqual(reader.call_count,1)
                    self.assertEqual(len(http.calls),1)
                    self.assertEqual(g.controls.reason,"force")
                    action,=j.items("action").values()
                    self.assertEqual(action.data["attempts"],1)
                    self.assertFalse(action.data["effects"])
                else:
                    stretch=await asyncio.wait_for(first_task,12);await owner.finish()
                    self.assertEqual(reader.call_count,1)
                    closed,=j.items("action").values()
                    self.assertEqual((closed.data["state"],closed.data["attempts"],closed.data["effects"]),("finished",1,[]))
                    self.assertEqual(len(h.n.rows("shell-output")),1)
                    self.assertEqual(len(http.calls),1 if arm=="drain" else 2 if arm in ("unknown","parent_ends","borrower_revision","common_revoked") else 3)
                    if arm in ("known","unknown","forbidden_tool","late_ack"):
                        self.assertEqual((owner.started,owner.ended),(2,2))
                    if arm=="unknown":
                        self.assertTrue(g.ledger.pending());self.assertEqual(owner.stop_reason(),"reconciliation_required")
                    if arm in ("parent_ends","borrower_revision","drain","common_revoked"):
                        self.assertEqual((owner.started,owner.ended),(1,1))
                    self.assertEqual(j.get("runtime",j.grant).data["state"],"released")
                    self.assertEqual(g.ledger.remaining(),g.grant.calls-(2 if arm in ("unknown","drain") else 3))
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
        peer=Provider(Backend("codex","gpt-offline-terra","codex_ephemeral",15,("synthetic",),max_output=10000))
        self.drive(run,profile=profile(),extra=(peer,),rounds=2,scheduling=Scheduling(exploration=False,image_cognition=True,image_recall=False,broadcast=True),options=dict(workspace=True,common_attention=True))
    def test_known_actual_A_B_A(self):self.exercise()
    def test_unknown_B_holds_A_next_provider(self):self.exercise("unknown")
    def test_unsolicited_tool_no_effect(self):self.exercise("forbidden_tool")
    def test_common_source_revoked_before_wire(self):self.exercise("common_revoked")
    def test_unselected_B_does_not_trigger_new_election(self):self.exercise("unselected")
    def test_existing_B_ordinary_session_is_not_borrowed(self):self.exercise("existing_session")
    def test_B_ordinary_session_race_declines_without_unit(self):self.exercise("session_race")
