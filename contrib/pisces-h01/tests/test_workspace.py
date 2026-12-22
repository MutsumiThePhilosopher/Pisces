"""C09, C16, M12. Same randomized evidence, model policy and limits in both arms."""
import asyncio
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical, millis
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.workspace import seen
from pisces_h01.runtime import session
from test_managed_native import bash
from test_prediction import event, forecast, file, result
from test_world import atom, define


def continuity(q):
    return json.loads(q["messages"][-1]["content"].split("\n",1)[1])


class Board(AsyncCase):
    def test_generated_pointers_in_nominations_do_not_hide_author_fields(self):
        from pisces_h01.continuity.workspace import sensitive_card
        from pisces_h01.codec import Rejected
        ref="cdefabcd-1234-4321-8987-eeeeffffeeee"
        target="abccefdd-3456-4211-8811-ebcbcccccddd"
        for kind,data in (
            ("common_observation",dict(pending=True)),
            ("common_reflection",dict(kind="wander",thread=target,id=ref,refs=[ref])),
            ("common_reflection",dict(kind="resume",thread=target,id="",refs=[ref])),
        ):
            item=dict(kind=kind,refs=[ref],target=target,changed=1000,data=data)
            before=canonical(item)
            self.assertFalse(sensitive_card(item))
            self.assertEqual(canonical(item),before)
            for value in (ref,"1234-4321-8987"):
                self.assertTrue(sensitive_card(dict(item,data=dict(data,reason=value))))
            with self.assertRaises(Rejected):
                sensitive_card(dict(item,refs=["1234-4321-8987"]))
            if kind=="common_reflection":
                for attrs in (dict(thread=ref),dict(refs=[target]),dict(id="1234-4321-8987")):
                    with self.assertRaises(Rejected):
                        sensitive_card(dict(item,data=dict(data,**attrs)))

    def test_C05_C09_projection_only_uuid_cannot_mask_a_belief_or_hide_personal_data(self):
        from pisces_h01.continuity.workspace import sensitive_card
        from pisces_h01.codec import Rejected
        ref="cdefabcd-1234-4321-8987-eeeeffffeeee"
        another="abccefdd-3456-4211-8811-ebcbcccccddd"
        row=dict(kind="belief",refs=[ref],target=another,changed=1000,
                 data=dict(prop=dict(args=["lamp"]),sources=[dict(ref_step=ref)]))
        before=canonical(row)
        self.assertFalse(sensitive_card(row))
        self.assertEqual(canonical(row),before)
        for value in (ref,"1234-4321-8987"):
            row["data"]["prop"]["args"]=[value]
            self.assertTrue(sensitive_card(row))
        row["data"]["prop"]["args"]=["lamp"]
        with self.assertRaises(Rejected):
            sensitive_card(dict(row,refs=["1234-4321-8987"]))

    def test_M12_C09_C16_prediction_drives_native_step_and_independent_recall(self):
        tag, old, new, hidden = ["z"+secrets.token_hex(7) for _ in range(4)]
        async def mock(p,a,q):
            items = continuity(q)["broadcast"]
            if not items:
                return bash("FINAL='quiet'")
            value = items[0]["value"]["data"]["readings"][0]["value"]
            return bash("printf '%s' '"+value+"' > review\nFINAL='observed'")
        async def run(case,enabled):
            self = case
            journal = Journal(self.control)
            (self.native.work/"h01").mkdir()
            f = self.native.work/"h01"/tag
            f.write_text(canonical({"choice":old}))
            with session(self.control) as r:
                r.drain()
                r.probe(tag,"choice")
                prediction=forecast(r,file(tag,"field",field="choice",equals=old),.99,horizon=60000)
                f.write_text(canonical({"choice":new}))
                obs=r.probe(tag,"choice")
                self.assertEqual(result(r,prediction)["status"],"contradicted")
                r.signal("other",hidden,hidden)
            self.native.append("thought", source="monolith",content=hidden)
            schedule = Scheduling(background=1,broadcast=enabled)
            async with self.env(respond=mock,scheduling=schedule,options=dict(workspace=True),
                                journal=journal) as (j,t,g,p):
                threads = Threads(j)
                sleeper = threads.open(tag)
                other = threads.open(hidden)
                for tid in (sleeper,other):
                    threads.transition(tid,1,"dormant","quiet")
                async with Host(g,self.native) as h:
                    stop=await h.step(t)
                    self.assertEqual(stop.finish,"local_final",stop)
                    await g.compiler.workspace.drain()
                    packet,q = p.calls[0]
                    self.assertEqual(len(p.calls),1)
                    self.assertNotIn(hidden,canonical(q))
                    self.assertNotIn(new,canonical(q["messages"][:-1]))
                    self.assertNotIn(new,canonical(continuity(q)["orientation"]))
                    self.assertNotIn(hidden,canonical(self.native.rows("prompt")))
                    self.assertEqual(threads.get(other)[0].data["state"],"dormant")
                    self.assertEqual(threads.get(sleeper)[0].data["state"],
                                     "runnable" if enabled else "dormant")
                    self.assertEqual(g.compiler.workspace.weight(sleeper),2 if enabled else 1)
                    items = continuity(q)["broadcast"]
                    self.assertEqual(len(items),int(enabled),items)
                    if os.environ.get("H01_EVIDENCE"):
                        from pisces_h01.codec import hashed
                        evidence = dict(synthetic=True, flags=dict(broadcast=enabled,background=1),
                            thread=t, linked=sleeper, linked_state=threads.get(sleeper)[0].data["state"],
                            competitor_visible=hidden in canonical(q),
                            observed_hash=hashed(new), written_hash=hashed((self.native.work/"review").read_text())
                                if (self.native.work/"review").exists() else None,
                            request=packet.envelope["request"], request_hash=packet.envelope["payload_hash"],
                            projection=dict(prediction=prediction,observation=obs),
                            candidates=[dict(id=i["id"],version=i["ref"],kind=i["value"]["kind"])
                                        for i in items], bytes=packet.manifest["broadcast_bytes"],
                            consumers=[j.detail(k)["facts"] for k in j.order
                                       if j.events[k]["kind"]=="workspace.consumed"])
                        dest = Path(os.environ["H01_EVIDENCE"])/("board-on.json" if enabled else "board-off.json")
                        dest.write_text(json.dumps(evidence,sort_keys=True,indent=2)+"\n")
                    path = self.native.work/"review"
                    self.assertEqual(path.exists(),enabled)
                    self.assertFalse(self.native.rows("message"))
                    if enabled:
                        self.assertEqual(path.read_text(),new)
                        item = items[0]
                        self.assertEqual(item["value"]["kind"],"prediction_error")
                        self.assertIn(obs,item["value"]["refs"])
                        self.assertEqual(item["value"]["data"]["prediction"],prediction)
                        self.assertEqual(packet.manifest["broadcast_bytes"],len(canonical(items).encode()))
                        self.assertLessEqual(packet.manifest["broadcast_bytes"],schedule.workspace_tokens)
                        evidence = j.detail(item["ref"])["facts"]
                        self.assertGreater(len(evidence["ranked"]),1)
                        self.assertTrue(any(x["kind"]=="recent" for x in evidence["ranked"]))
                        self.assertEqual(j.get("access",seen(t,item["id"])).data["request"],stop.units[0])
                        self.assertEqual(j.get("access","link."+sleeper).data["ref"],item["ref"])
                        self.assertEqual(j.get("access","expect."+item["id"]).data["ref"],item["ref"])
                        b=g.grant.backends["codex"]
                        self.assertFalse(list(g.compiler.workspace.visible(t,b)))
                        self.assertEqual(len(list(g.compiler.workspace.visible(sleeper,b))),1)
                    else:
                        self.assertNotIn(new,canonical(q))
                        self.assertFalse(j.items("workspace"))
                        self.assertFalse(j.items("access"))
            self.assertEqual(replay(self.control).checksum(),journal.checksum())
        asyncio.run(run(self,True))
        second=Board()
        try:
            second.setUp()
            asyncio.run(run(second,False))
        finally:
            second.doCleanups()

    def test_M12_deadline_age_and_dependency_changes(self):
        self.clock.t = millis()
        j = Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)
        data = "rare"+secrets.token_hex(4)
        with self.open() as r:
            define(r,"reading")
            instance=atom("reading",data)
            r.report(instance,self.root,"source","account",source_class="document_claim")
        async def test(j,t,g,p):
            w=g.compiler.workspace
            first=await g.submit(invoke(t))
            self.assertTrue(first.usable)
            entries=continuity(p.calls[0][1])["broadcast"]
            self.assertEqual(len(entries),1)
            self.assertIn(data,canonical(entries))
            row=j.get("unit",first.id).data
            other=Threads(j).open()
            b=g.grant.backends["codex"]
            self.assertTrue(list(w.visible(other,b)))
            with self.open() as r:
                r.report(instance,self.root,"second","other account",
                         source_class="document_claim",polarity=False)
            await w.update()
            self.assertFalse(g.valid(row))
            self.clock.advance(50)
            self.assertFalse(list(w.visible(other,b)))
            self.assertEqual(j.get("thread",t).version,1)
        self.drive(test,journal=j,options=dict(workspace=True),scheduling=Scheduling(broadcast_ms=40))

    def test_C09_forecast_changes_local_clock_no_permit(self):
        self.clock.t = millis()
        j = Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)
        with self.open() as r:
            forecast(r,event("r"+secrets.token_hex(7),value="truth"),.6,horizon=60000)
        async def test(j,t,g,p):
            w=g.compiler.workspace
            await w.update()
            await w.drain()
            self.assertEqual(w.deadlines(),[self.clock()+60000])
            for _ in range(3):
                await w.update()
            self.assertEqual(sum(e["kind"]=="workspace.broadcast" for e in j.events.values()),1)
            self.clock.advance(61000)
            self.assertFalse(w.deadlines())
            self.assertFalse(g.ledger.current())
        self.drive(test,journal=j,options=dict(workspace=True))

    def test_C05_projection_change_during_model_fences_proposal(self):
        name="reading"+secrets.token_hex(8)
        subject=atom("theme",name)
        with session(self.control) as r:
            define(r,"theme")
            r.report(subject,self.root,"draft","caption",source_class="document_claim")
        async def test(j,t,g,p):
            async def mock(pkt,a,q):
                readings = [x["value"] for x in continuity(q)["broadcast"]
                            if x["value"]["kind"]=="belief"]
                self.assertIn(name,canonical(readings))
                self.assertTrue(pkt.envelope["readset"])
                with session(self.control) as r:
                    r.report(subject,self.root,"edition","correction",
                             polarity=False,source_class="document_claim")
                return bash("printf error > unsafe\nFINAL='discard'")
            p.respond=mock
            async with Host(g,self.native) as h:
                block=await h.step(t)
                self.assertIn("stale_at_proposal",block.errors,block)
                self.assertFalse((self.native.work/"unsafe").exists())
                self.assertEqual([a.data["state"] for a in j.items("action").values()],["rejected"])
        self.drive(test,options=dict(workspace=True))

    def test_M14_quiet_is_a_proposal_and_refused_material_does_not_stage(self):
        token=secrets.token_hex(9)
        async def mock(pkt,a,q):
            denied=canonical(dict(status="archived",page="forged",reason="close"))
            page=canonical(dict(status="dormant",reason="put aside",open=[token]))
            return bash("if printf %s '"+denied+"' | continuity keep; then exit 1; fi\n"
                        "printf %s '"+page+"' | continuity keep\nFINAL='quiet'")
        async def test(j,t,g,p):
            async with Host(g,self.native) as h:
                res=await h.step(t)
                self.assertEqual(res.finish,"local_final",res)
                state,w=Threads(j).get(t)
                self.assertEqual(state.data["state"],"dormant")
                self.assertNotIn("forged",canonical(w.data))
                self.assertEqual(w.data["material"]["open"],[token])
                self.assertEqual(len(p.calls),1)
        self.drive(test,respond=mock,options=dict(workspace=True))
