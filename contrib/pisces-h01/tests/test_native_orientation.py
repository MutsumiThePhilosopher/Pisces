"""Evidence for legacy responder deferrals, native recall and intentional working notes."""
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_workspace import continuity

READ = "traj tail --full-scan -n 6 --filter type=thought,observation,action,final"


def evidence(name, **observed):
    if os.getenv("H01_EVIDENCE"):
        (Path(os.environ["H01_EVIDENCE"])/(name+".json")).write_text(
            canonical(dict(observed, synthetic=True))+"\n")


class Orientation(AsyncCase):
    def test_M01_C09_C13_historical_requests_do_not_displace_recent_material(self):
        n=self.native
        old, clue=["item"+secrets.token_hex(7) for _ in range(2)]
        origin=n.append("message",content="Prior question.",to=n.name,**{"from":"source"})
        n.append("action",source="responder",request=old,trigger_step=origin,content="Handoff.")
        n.append("thought",source="monolith",content=clue)
        def pending():
            return json.loads(n.call("chat","pending","--json").stdout)
        self.assertEqual(pending()[0]["request"],old)
        frames=[]
        async def respond(packet,a,q):
            if packet.envelope["role"]=="recap":
                return canonical(dict(summary="A past observation.",themes=[],step_ids=[]))
            v=continuity(q)
            frames.append(dict(offers=[x["value"]["kind"] for x in v["broadcast"]],
                               old_promise=old in canonical(v["broadcast"]),
                               interest=clue in canonical(v["broadcast"]),
                               advertises=READ in canonical(q)))
            return bash("FINAL='Taking a break.'")
        async def run(j,t,g,p):
            async with Host(g,n) as h:
                for _ in range(2):
                    self.assertEqual((await h.step(t)).finish,"local_final")
        self.drive(run,respond=respond,options=dict(workspace=True))
        remaining=pending()
        self.assertEqual([x["request"] for x in remaining],[old])
        evidence("historical-deferral",requests=frames,still_pending=len(remaining))
        self.assertEqual(len(frames),2)
        self.assertTrue(all(not v["old_promise"] and "promise" not in v["offers"] for v in frames),frames)
        self.assertTrue(frames[0]["interest"],frames)
        self.assertTrue(all(v["advertises"] for v in frames))

    def test_M01_D02_C13_native_recall_behind_a_busy_journal(self):
        n=self.native
        clue="book"+secrets.token_hex(8)
        n.append("thought",source="monolith",content=clue)
        found=[]
        async def respond(packet,a,q):
            if packet.envelope["role"]=="recap":
                return canonical(dict(summary="Earlier episode.",themes=[],step_ids=[]))
            found.append(clue in canonical(q))
            if len(found)==1:
                return bash(READ)
            if found[-1]:
                return bash("printf %s '"+clue[::-1]+"' > reconsidered\nFINAL='A connection.'")
            return bash("FINAL='Unknown.'")
        async def run(j,t,g,p):
            for _ in range(18):
                j.emit("runtime.clock")
            self.assertNotIn(clue,n.call("traj","tail","-n","10").stdout)
            async with Host(g,n) as h:
                result=await h.step(t)
                self.assertEqual(result.finish,"local_final")
                advertised=READ in canonical(p.calls[0][1])
                f=n.work/"reconsidered"
                used=f.exists() and f.read_text()==clue[::-1]
                evidence("typed-recall",calls=len(found),found=found,used=used,
                         advertised=advertised,raw_tail_has_thought=False)
                self.assertEqual(found,[False,True])
                self.assertTrue(used)
                self.assertTrue(advertised)
        from pisces_h01.continuity.scheduler import Scheduling
        self.drive(run,respond=respond,options=dict(workspace=True),scheduling=Scheduling(broadcast=False))

    def test_C01_C13_automatic_pause_cannot_replace_an_explicit_note(self):
        tag="draft"+secrets.token_hex(6)
        same="pause"+secrets.token_hex(7)
        frames=[]
        async def respond(packet,a,q):
            if packet.envelope["role"]=="recap":
                return canonical(dict(summary="Past.",themes=[],step_ids=[]))
            focus=continuity(q)["focus"]
            frames.append(focus)
            if len(frames)==2:
                return bash("printf %s '"+canonical({"note":tag})+"' | continuity keep\nFINAL='Saved.'")
            if len(frames)==3:
                return bash("printf %s '"+canonical({"position":"3"})+"' | continuity keep")
            return bash("FINAL='"+same+"'")
        async def run(j,t,g,p):
            async with Host(g,self.native) as h:
                for _ in range(4):
                    self.assertEqual((await h.step(t)).finish,"local_final")
        self.drive(run,respond=respond,options=dict(workspace=True))
        tid=frames[0]["thread"]
        work=Threads(replay(self.control)).get(tid)[1].data["material"]
        saved=work.get("note")==tag
        states=[f.get("note_source") for f in frames]
        final_count=sum(x.get("content")==same for x in self.native.rows("final"))
        evidence("note-source",sources=states,retained=saved,position=work.get("position"),
                 independent_finals=final_count,requests=len(frames))
        self.assertTrue(saved,states)
        self.assertEqual(final_count,3)
        self.assertEqual(work["position"],"3")
        self.assertEqual(frames[1]["workset"]["material"]["note"],same)
        self.assertEqual(states,[None,"previous_final","kept","kept","kept"])
        self.assertEqual(frames[-1]["workset"]["material"]["note"],tag)
