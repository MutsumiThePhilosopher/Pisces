"""Long personal history, revocation, receipt visibility and stable dialogue."""
import asyncio
import datetime
import json
import os
import tempfile
from pathlib import Path

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,chat,call
from pisces_h01.codec import canonical,hashed,millis
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import confirmed,read
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.cognitiond import Cognition
from test_native_history import settings,save
from test_managed_native import bash
from test_prompt_render import terra_capture
from test_slack_pair import OWNER
from test_window_ladder import label,coordinates,common
from support import Clock
import test_managed_direct as base


def paired():
    return dict(paired_dm=True,profile=settings()["profile"],calls=16,
                receive=15000,tool_seconds=20,options=dict(workspace=True),
                scheduling=Scheduling().window())


def dated(n,peer,number=52):
    """Native append under a synthetic clock. Never edit a written step."""
    steps=[]
    letters=[]
    original=n.env["PATH"]
    with tempfile.TemporaryDirectory() as scratch:
        stamp=Path(scratch)/"perl"
        n.env["PATH"]=scratch+os.pathsep+original
        try:
            for i in range(number):
                t=datetime.datetime(2020,1,1)+datetime.timedelta(days=i)
                stamp.write_text("#!/bin/sh\nif [ \"$1\" = '-MTime::HiRes=gettimeofday' ]; then\n"+
                    "  printf '%s\\n' '"+t.isoformat()+".000Z'\nelse exec /usr/bin/perl \"$@\"; fi\n")
                stamp.chmod(0o700)
                marker=label()
                msg=marker+" "+("old report "*250)+"🌙"
                a,b=(peer,"pisces") if not i%2 else ("pisces",peer)
                letters.append(marker)
                steps.append(n.append("message",source="chat",content=msg,**{"from":a,"to":b}))
        finally:
            n.env["PATH"]=original
    return steps,letters


class Personal(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_prior_versions_lost_outside_current_slice(self):
        from types import SimpleNamespace
        from pisces_h01.continuity import scope,capacity
        rows={}
        # The source of a carried-forward edit can be outside the current
        # context. Unrelated new notes remain accessible after a withdrawal.
        first,second,third,other,orig=(label() for _ in range(5))
        for trigger,prior,visible in [(first,None,[orig,first]),(second,first,[second]),
                                      (third,second,[third]),(other,None,[other])]:
            rows[trigger]=SimpleNamespace(data=dict(schema=scope.NOTES,trigger=trigger,
                                      previous_source=prior,sources=visible))
        view=SimpleNamespace(items=lambda kind:rows)
        self.assertEqual(scope.retired_notes(view,{orig}),{orig,first,second,third})
        self.assertEqual(scope.retired_notes(view,{third}),{third})
        prefix=[dict(role="user",content=id_) for id_ in
                [orig,first,second,third,"reply","previous"]]
        self.assertEqual(capacity.fit_dialogue(prefix,lambda:False,3),3)
        self.assertEqual([x["content"] for x in prefix[1:]],[third,"reply","previous"])
        self.assertEqual(capacity.fit_dialogue(prefix,lambda:False,0),0)

    def test_V05_V10_prior_experience_notes_and_trigger(self):
        n=self.native
        a,b=label(),label()
        line=label()
        note="\n".join(f"Line {i}. A disagreement was reported. {label()}" for i in range(33))+"\n"+line
        async def scenario(j,t,g,p):
            history=[]
            failures=[]
            async def responder(packet,activity,block):
                try:
                    role=packet.envelope["role"]
                    reply=note if role=="notes" else "A response "+label()
                    wire,result=terra_capture(packet,g.grant,reply,
                        usage=dict(inputTokens=53078,outputTokens=739,reasoningOutputTokens=43))
                    system=wire["thread"]["params"]["baseInstructions"]
                    text=wire["turn"]["params"]["input"][0]["text"]
                    history.append((role,system,text,packet.manifest))
                    return result["response"]
                except Exception as exc:
                    failures.append(exc)
                    raise
            p.respond=responder
            async with Host(g,n) as host:
                dm=Paired(host,self.store,self.start)
                from sandbox.slack_gate import address
                # Historical traffic predates the reply lease. Inserting it after
                # the trigger would rightly activate Headlong's duplicate guard.
                await dm.poll()
                with self.store.locked():
                    peer=address(bytes.fromhex(self.store.read(self.store.root/"identity")["salt"]),
                                 self.store.verify()["binding"])
                steps,stamps=await asyncio.to_thread(dated,n,peer)
                self.post(a)
                await dm.poll()
                self.assertEqual(dm.ready()[-1]["ticket"]["address"],peer)
                self.assertTrue([r for r in n.rows("message") if r["ts"].startswith("2020-")])
                await dm.respond()
                if failures:
                    raise failures[0]
                self.post(b)
                await dm.poll()
                await dm.respond()
                if failures:
                    raise failures[0]
                self.assertEqual(self.count(),2)
                self.assertEqual([v[0] for v in history],["responder","notes"]*2)
                for i,(role,system,text,m) in enumerate(history):
                    self.assertTrue(all(mark in text for mark in stamps),(role,len(text)))
                    self.assertIn("2020-01-01",text)
                    self.assertNotIn(" days ago]",text)
                    self.assertNotIn(stamps[0],system)
                    self.assertGreater(len(text.encode()),131072)
                    self.assertTrue(set(steps)<=set(m["included"][0]["visible_steps"]))
                    if i>=2:
                        self.assertIn(line,text)
                        self.assertNotIn(line,system)
                        self.assertIn(b,text)
                    if role=="responder":
                        self.assertEqual(json.loads(text)[-2]["content"],a if i==0 else b)
                self.assertEqual(history[0][1],history[2][1])
                first,second=[v[2].encode() for v in history[::2]]
                stable=common(first,second)
                self.assertGreater(stable/len(first),.97)
                self.assertTrue(any(note in f.read_text() for f in (n.id/"memories").glob("*.md")))
                save("dialogue.json",dict(historical=len(stamps),bytes=list(map(len,(first,second))),
                     notes_lines=len(note.splitlines()),stable_bytes=stable,
                     first_year=2020,unique_claims=self.count(),timestamps="absolute"))
            self.assertEqual(j.checksum(),replay(self.control).checksum())
        self.drive(scenario,**paired())

    def test_V05_mature_activity_has_time_but_is_never_current(self):
        clock=Clock()
        clock.t=millis()
        mono=lambda:clock.t/1000
        cfg=paired()
        cfg.update(journal=Journal(self.control,clock=clock,monotonic=mono),
                 clock=dict(now=clock,monotonic=mono),duration=3200000)
        phrase=label()
        async def scenario(j,t,g,p):
            seen=[]
            async def provide(packet,activity,block):
                role=packet.envelope["role"]
                if role=="monolith":
                    return bash("traj append --field type=thought --field source=monolith "+
                                "--field content="+phrase+"\nFINAL='done'")
                if role=="notes":
                    return "UNCHANGED"
                seen.append(read(block["messages"][-1]))
                return "The record is earlier."
            p.respond=provide
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                owner=Cognition(host,direct=dm)
                await owner.opportunity()
                self.assertEqual((await owner.foreground).finish,"local_final")
                clock.advance(2050000)
                self.post(label())
                await dm.poll()
                await dm.respond()
                self.assertEqual(self.count(),1)
            latest=seen[0]["recent_activity"]
            self.assertFalse(latest["active"])
            self.assertIn(phrase,canonical(latest))
            self.assertGreater(clock.t-latest["recent"][0]["observed_ms"],900000)
            save("older-activity.json",dict(active=latest["active"],age=clock.t-latest["recent"][0]["observed_ms"]))
        self.drive(scenario,**cfg)

    def test_V11_V13_retraction_and_paired_revision(self):
        old,correct,new=label(),label(),label()
        earlier,latest=label(),label()
        async def scenario(j,t,g,p):
            frames=[]
            mono=[]
            def probe(calls):
                mono.append(read(confirmed(calls[-1]["messages"])))
                return chat(bash("FINAL='done'"))
            h=HTTP(probe)
            g.providers["deepseek"]=engine=DeepSeek(g.grant.backends["deepseek"],h)
            async def text(packet,activity,block):
                if packet.envelope["role"]=="recap":
                    return canonical(dict(summary="A recorded exchange.",themes=["conversation"],step_ids=[]))
                frames.append((packet.envelope["role"],canonical(block),packet.manifest))
                if packet.envelope["role"]=="notes":
                    return "Report about "+(old if len(frames)==2 else "a revision.")
                return earlier if len(frames)==1 else latest if len(frames)==3 else "No further change."
            p.respond=text
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                owner=Cognition(host,direct=dm)
                self.post(old)
                item=self.web.items[-1]
                await dm.poll()
                await dm.respond()
                self.assertEqual(self.count(),1)
                await owner.opportunity()
                t=owner.flash_exploration
                self.assertTrue(t)
                for i in range(2):
                    s=await owner.foreground if not i else await host.step(t)
                    if h.failure:
                        raise h.failure
                    self.assertEqual(s.finish,"local_final",s)
                    self.assertIn(earlier,canonical(mono[i]))
                    self.assertIn(old,canonical(h.calls[i]))
                    self.assertEqual(canonical(h.calls[i]).count(earlier),1)
                self.assertEqual(engine.evidence[0]["segment"],engine.evidence[1]["segment"])
                self.time+=4
                item.update(text=correct,edited=dict(user=OWNER["user"],ts=f"{self.time}.100000"))
                await dm.poll()
                await dm.respond()
                self.assertEqual(self.count(),2)
                self.assertIn(correct,frames[2][1])
                for role,body,m in frames[2:]:
                    self.assertNotIn(old,body,role)
                    self.assertNotIn(earlier,body,role)
                    self.assertIn("withdrawn",[o["why"] for o in m["omitted"]])
                self.assertEqual((await host.step(t)).finish,"local_final")
                self.assertIn(latest,canonical(h.calls[-1]))
                self.assertIn(correct,canonical(h.calls[-1]))
                self.assertNotIn(old,canonical(h.calls[-1]))
                self.assertNotIn(earlier,canonical(h.calls[-1]))
                self.assertEqual(engine.evidence[-1]["rollover"],"source_withdrawn")
                self.time+=4
                self.web.items.pop()
                self.web.items.append(dict(type="message",subtype="message_deleted",hidden=True,
                   deleted_ts=item["ts"],ts=f"{self.time}.300000",previous_message=item))
                self.post(new)
                await dm.poll()
                await dm.respond()
                self.assertEqual(self.count(),3)
                self.assertEqual([role for role,_,_ in frames],["responder","notes"]*3)
                self.assertIn(new,frames[-2][1])
                for role,body,m in frames[-2:]:
                    self.assertNotIn(correct,body,role)
                    self.assertNotIn(old,body,role)
                    self.assertNotIn(latest,body,role)
                self.assertEqual((await host.step(t)).finish,"local_final")
                self.assertIn(new,canonical(h.calls[-1]))
                self.assertNotIn(correct,canonical(h.calls[-1]))
                self.assertEqual(engine.evidence[-1]["rollover"],"source_withdrawn")
                save("withdrawals.json",dict(rollovers=[x["rollover"] for x in engine.evidence],
                     roles=[x[0] for x in frames],unique_claims=self.count(),
                     previous_receipt_count=canonical(h.calls[1]).count(earlier),
                     raw_original_retained=any(m["content"]==old for m in self.native.rows("message"))))
            self.assertEqual(j.checksum(),replay(self.control).checksum())
        self.drive(scenario,**settings())
