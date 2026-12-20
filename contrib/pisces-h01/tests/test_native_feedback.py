"""Actual shellm, broker and context, with a deterministic forced DeepSeek rollover."""
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_managed_native import bash


class NativeFeedback(AsyncCase):
    def test_M01_D02_D04_C13_tools_survive_context_boundary_and_choose_next_action(self):
        seed=secrets.token_hex(12)
        unique=secrets.token_hex(8)
        original="source-"+secrets.token_hex(4)
        target="saved-"+secrets.token_hex(4)
        self.native.work.mkdir(exist_ok=True)
        (self.native.work/original).write_text(seed)
        proposals=[call("sandbox_job","cat "+original+"; printf 1 >> executions"),
                   call("sandbox_job","printf unavailable >&2; exit 7")]
        captured={}
        def serve(calls):
            rows=calls[-1]["messages"]
            if len(calls)==1:
                self.assertNotIn(seed,canonical(rows))
                # This is an opaque synthetic fixture, never a stored model trace.
                return chat(tools=proposals,opaque=unique*2350)
            if len(calls)!=2:
                return chat(bash("FINAL='unexpected'"))
            self.assertNotIn(unique,canonical(rows))
            self.assertEqual([m["role"] for m in rows],["system","user"])
            last=json.loads(rows[-1]["content"])
            rendered="\n".join(m["content"] for m in last["input"][:-1])
            captured.update(stdout=seed in rendered,stderr="unavailable" in rendered,
                            exit_code="[exit]\n7" in rendered,opaque=unique in rendered)
            if all(captured[k] for k in ("stdout","stderr","exit_code")):
                return chat(bash("printf %s "+seed[::-1]+" > "+target+"\nFINAL='Observed.'"))
            return chat(bash("FINAL='Missing observation.'"))
        async def run(j,t,g,p):
            wire=HTTP(serve)
            g.providers["deepseek"]=d=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                result=await host.step(t)
                if wire.failure:raise wire.failure
                observed=self.native.work/target
                rendered=self.native.rows("shell-output")
                matched=[x for x in rendered if x.get("tool")=="sandbox_job"]
                bundle=dict(calls=len(wire.calls),rollover=d.evidence[-1]["rollover"],
                            origin=hashed(seed),present=captured,
                            result_used=observed.exists() and observed.read_text()==seed[::-1],
                            recorded=len(matched),exit_statuses=[x["exit"] for x in matched],
                            submitted=len(j.items("unit")),finish=result.finish,
                            executions=(self.native.work/"executions").read_text().count("1"))
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"native-feedback.json").write_text(canonical(bundle))
                self.assertEqual(bundle["rollover"],"context_boundary",bundle)
                self.assertTrue(bundle["result_used"],bundle)
                self.assertEqual(bundle["calls"],2)
                self.assertEqual(bundle["submitted"],2)
                self.assertEqual(bundle["executions"],1)
                self.assertEqual(bundle["exit_statuses"],[0,7])
                self.assertEqual(result.finish,"local_final")
                self.assertNotIn(unique,canonical(self.native.rows()))
                unit=list(j.items("unit").values())[-1].data
                for block in matched:
                    self.assertEqual(block["run_id"],result.run)
                    self.assertIn(block["action_ref"],unit["manifest"]["refs"])
                    self.assertIn(block["step_id"],unit["manifest"]["refs"])
        self.drive(run,profile=profile(max_input=32768),tool_seconds=20)
        self.assertEqual(len(replay(self.control).items("unit")),2)

    def test_C13_D02_last_permit_records_result_without_reexecution(self):
        async def run(j,t,g,p):
            wire=HTTP([chat(tools=[call("sandbox_job","printf completed; printf x >> count")])])
            g.providers["deepseek"]=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                result=await host.step(t)
                self.assertEqual(result.finish,"budget",result)
                self.assertEqual(len(wire.calls),1)
                self.assertEqual((self.native.work/"count").read_text(),"x")
                rows=[x for x in self.native.rows("shell-output") if x.get("tool")]
                self.assertEqual([x["stdout"] for x in rows],["completed"])
                self.assertFalse(g.ledger.pending())
        self.drive(run,calls=1,profile=profile(calls=1))

    def test_D02_D04_long_series_latest_observation_pinned(self):
        memory=self.native.id/"memories"
        memory.mkdir(exist_ok=True)
        names=["read_"+secrets.token_hex(5) for _ in range(14)]
        tags=[secrets.token_hex(6) for _ in names]
        for title,tag in zip(names,tags):
            (memory/(title+".md")).write_text(tag+"\n"+("海潮与月色。" * 320))
        def reply(calls):
            i=len(calls)-1
            m=calls[-1]["messages"]
            if i:
                self.assertIn(tags[i-1],canonical(m))
            if i==len(names):
                return chat(bash("FINAL='Done reading.'"))
            return chat(tools=[call("memory_read",names[i])])
        async def run(j,t,g,p):
            wire=HTTP(reply)
            g.providers["deepseek"]=d=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                result=await host.step(t)
                if wire.failure:raise wire.failure
                self.assertEqual(result.finish,"local_final",(result,len(wire.calls)))
                self.assertTrue(any(x["rollover"]=="context_boundary" for x in d.evidence))
                self.assertEqual(len(wire.calls),len(names)+1)
                self.assertTrue(all(len(canonical(x).encode())<=65536 for x in wire.calls))
                self.assertEqual(len([x for x in self.native.rows("shell-output")
                                      if x.get("tool")=="memory_read"]),len(names))
        self.drive(run,calls=18,profile=profile(calls=18,max_input=65536))

    def test_D02_D04_sandbox_final_stops_before_another_call(self):
        tag="anchor-"+secrets.token_hex(8)
        async def run(j,t,g,p):
            cmd="printf a >> attempts\nFINAL='"+tag+"'"
            wire=HTTP([chat(tools=[call("sandbox_job",cmd)]),
                       chat(bash("FINAL='unwanted extra request'"))])
            g.providers["deepseek"]=d=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                result=await host.step(t)
                if wire.failure:raise wire.failure
                finals=[r for r in self.native.rows("final") if r["run_id"]==result.run]
                actions=[a.data for a in j.items("action").values()]
                bundle=dict(calls=len(wire.calls),executions=len(actions),
                    matching_final=len(finals)==1 and finals[0]["content"]==tag,
                    terminal=result.finish,units=len(j.items("unit")),
                    tool_exit=actions[0]["rc"],stdout_bytes=actions[0]["sizes"]["stdout"],
                    committed=(self.native.work/"attempts").read_text()=="a",
                    pending=len(g.ledger.pending()) if g.ledger.pending() else 0)
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"tool-final.json").write_text(canonical(bundle))
                self.assertEqual(bundle,dict(calls=1,executions=1,matching_final=True,terminal="local_final",
                    units=1,tool_exit=0,stdout_bytes=0,committed=True,pending=0))
                self.assertFalse(any(s.pending for s in d.transcripts.values()))
                block,=[x for x in self.native.rows("shell-output") if x.get("tool")]
                self.assertEqual(block["stderr"],"")
                self.assertNotIn(tag,canonical(block))
        self.drive(run,profile=profile())
        self.assertEqual(len(replay(self.control).items("action")),1)

    def test_D02_sandbox_file_empty_final_and_failure(self):
        note="file-"+secrets.token_hex(8)
        commands=["FINAL='unconfirmed'; exit 7","printf 'FINAL=just-data'","FINAL_FILE=unavailable",
                  "printf "+note+" > note; FINAL_FILE=note",
                  "FINAL=''"]
        async def run(j,t,g,p):
            wire=HTTP([chat(tools=[call("sandbox_job",cmd)]) for cmd in commands]+
                      [chat(bash("FINAL='unexpected'"))])
            g.providers["deepseek"]=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                for expected,n in [(note,4),("",5)]:
                    result=await host.step(t)
                    if wire.failure:raise wire.failure
                    self.assertEqual(result.finish,"local_final",result)
                    self.assertEqual(len(wire.calls),n)
                    finals=[r["content"] for r in self.native.rows("final") if r["run_id"]==result.run]
                    self.assertEqual(finals,[expected])
                self.assertEqual([r["exit"] for r in self.native.rows("shell-output") if r.get("tool")],
                                 [7,0,1,0,0])
                self.assertFalse(g.ledger.pending())
        self.drive(run,profile=profile())

    def test_D02_final_in_batch_does_not_execute_suffix_or_reuse_open_protocol(self):
        batch=[call("memory_read","index"),call("sandbox_job","FINAL='pause'"),
               call("sandbox_job","touch should_not_exist")]
        async def run(j,t,g,p):
            wire=HTTP([chat(tools=batch),chat(bash("FINAL='fresh'"))])
            g.providers["deepseek"]=d=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                first=await host.step(t)
                self.assertEqual(first.finish,"local_final",first)
                self.assertEqual(len(wire.calls),1)
                self.assertFalse((self.native.work/"should_not_exist").exists())
                self.assertEqual(len(j.items("action")),2)
                self.assertFalse(any(s.pending for s in d.transcripts.values()))
                later=await host.step(t)
                if wire.failure:raise wire.failure
                self.assertEqual(later.finish,"local_final",later)
                self.assertEqual([m["role"] for m in wire.calls[-1]["messages"]],["system","user"])
                self.assertEqual([r["content"] for r in self.native.rows("final")],["pause","fresh"])
                self.assertFalse(g.ledger.pending())
        self.drive(run,profile=profile())
