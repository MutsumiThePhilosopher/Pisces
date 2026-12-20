"""H03 shared view over the local paired inbox and actual Gateway packets."""
import asyncio

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import change, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers import increment
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_managed_direct as base
from test_workspace import continuity


class SharedMind(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post

    def exercise(self, mode):
        enabled=mode!="off"

        async def run(j,_,g,p):
            ts=Threads(j)
            relevant=ts.open("Tide record",delta=dict(note="The inlet runs east after slack." + (" Observed at noon."*85 if mode=="capacity" else ""),
                                                        draft="Current field draft.",position="Page four.",
                                                        questions=["Has the east gauge drifted?"]))
            unrelated=ts.open("Separate work",delta={"note":"unrelated-core-marker"})
            private=ts.open("Outside allowed domain",delta={"note":"private-core-marker"},domains=("private",))
            archive=ts.open("Field notebook",delta={"note":"Signed passage: east after slack."})
            support=ts.get(archive)[1].ref
            ts.revise(relevant,1,{"impression":dict(cue="tide",statement="Likely an eastward flow.",
                assessment="tentative",supports=[support],challenges=[])},impression_refs=[support])
            thread,work=ts.get(relevant)
            seg=uuid4()
            j.emit("focus.acquired",[change("service",seg,None,dict(owner=j.epoch,state="active",
                segment=seg,thread=relevant,role="monolith",at=j.clock()))],[thread.ref],{})
            j.emit("focus.arbitration",[change("runtime",g.grant.id,None,dict(epoch=j.epoch,
                subject=relevant,state="admitted"))],[thread.ref],{})
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start,route=lambda _ : ((relevant,private),()))
                self.post("What did you conclude and what still needs checking?")
                await dm.poll()
            reply,=dm.ready()
            proof=j.get("reply",reply["id"]).ref
            proposal=invoke(dm.thread,role="responder",body="Report the reading",sources=(proof,))

            # A responder designation and a routable thread alone do not bind a reply.
            if mode=="scope":
                unbound=await g.submit(invoke(dm.thread,role="responder",body="Unbound request"))
                self.assertTrue(unbound.usable)
                self.assertNotIn("shared_mind_schema",continuity(p.calls[-1][1]))

            def correct():
                ts.revise(relevant,ts.get(relevant)[0].version,{"note":"Corrected: inlet runs west."})
            if mode=="pre":
                reserve=g.ledger.reserve
                def crossed(packet,*args,**kwargs):
                    saved=reserve(packet,*args,**kwargs)
                    correct()
                    return saved
                g.ledger.reserve=crossed
            if mode=="late":
                async def reply_to_old(pkt,act,wire):
                    self.assertIn("east after slack",canonical(wire))
                    correct()
                    return "An offline response"
                p.respond=reply_to_old
            outcome=await g.submit(proposal)
            if mode=="pre":
                self.assertEqual(outcome.state,"rejected")
                self.assertFalse(outcome.usable)
                self.assertFalse(p.calls)
                self.assertFalse(j.get("unit",outcome.id).data.get("presented"))
                return

            self.assertTrue(p.calls,outcome.receipt.reason)
            pkt,wire=p.calls[-1]
            data=continuity(wire)
            from pisces_h01.continuity.providers.compat import render
            import json
            _,rendered=render(pkt,g.grant,False)
            self.assertEqual(json.loads(rendered),wire["messages"])
            self.assertNotIn("unrelated-core-marker",canonical(data))
            self.assertNotIn("private-core-marker",canonical(data))
            self.assertEqual(outcome.usable,mode!="late",outcome.receipt.reason)
            if enabled and mode!="capacity":
                mem,=data["shared_working_memory"]
                self.assertEqual(mem["work_ref"],work.ref)
                self.assertEqual(mem["material"]["questions"],["Has the east gauge drifted?"])
                self.assertEqual(mem["impression"]["assessment"],"tentative")
                self.assertNotIn("focus",data)
                snap,=data["shared_focus"]
                self.assertEqual(snap,dict(thread=relevant,focus=True,state="active"))
                self.assertTrue(any(work.ref in part["refs"] and support in part["refs"]
                    for part in pkt.manifest["included"] if part["kind"]=="shared_working_memory"))
                if mode=="scope":
                    # Same prefix shape, distinct request, same stable working material.
                    svc=j.get("service",seg)
                    j.emit("focus.yielded",[change("service",seg,svc,dict(svc.data,state="local_final"))],
                           [svc.ref],{})
                    ts.transition(relevant,ts.get(relevant)[0].version,"dormant","Waiting for tomorrow")
                    again=await g.submit(proposal)
                    self.assertTrue(again.usable,again.receipt.reason)
                    new=continuity(p.calls[-1][1])
                    self.assertEqual(new["shared_working_memory"],data["shared_working_memory"])
                    self.assertEqual(new["shared_focus"][0]["state"],"paused")
                    delta=increment.state_delta(data,new)
                    self.assertIn("shared_working_memory",delta["unchanged"])
                    self.assertEqual(increment.state_apply(data,increment.write(delta)),new)
            if not enabled or mode=="capacity":
                self.assertNotIn("shared_working_memory",data)
                self.assertFalse(any(x["kind"]=="shared_working_memory" for x in pkt.manifest["included"]))
                self.assertNotIn(support,pkt.manifest["refs"])
                if mode=="capacity":
                    self.assertTrue(any(x["kind"]=="shared_working_memory" and x["why"]=="capacity"
                                        for x in pkt.manifest["omitted"]))
            self.assertFalse(j.items("action") or g.ledger.pending())

        self.drive(run,calls=12,paired_dm=True,options=dict(workspace=True),
                   scheduling=Scheduling(shared_mind=enabled,
                           context_bytes=2400 if mode=="capacity" else 96*1024))

    def test_scoped_work_and_live_focus(self): self.exercise("scope")
    def test_opt_out_preserves_old_wire(self): self.exercise("off")
    def test_revision_after_reserve_prevents_dispatch(self): self.exercise("pre")
    def test_revision_after_presentation_rejects_old_result(self): self.exercise("late")
    def test_capacity_omission_excludes_sources_and_material(self): self.exercise("capacity")
