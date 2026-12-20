"""D02: a randomized observation available only to a real sandbox, later used in a native action."""
from pathlib import Path
import json
import os
import secrets

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from pisces_h01 import budget
from pisces_h01.codec import canonical, hashed
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_managed_native import bash


class Tools(AsyncCase):
    def test_D01_D05_M11_model_sees_error_and_revises_without_executing_proposal(self):
        invalid=call("go_somewhere","printf no > escaped")
        attempted=call("sandbox_job","touch also_forbidden")
        valid=call("sandbox_job","printf worked > valid")
        def serve(calls):
            current=calls[-1]
            system=current["messages"][0]["content"]
            self.assertEqual(current["messages"][0]["role"],"system")
            labels=[]
            for tool in current["tools"]:
                fn=tool["function"]
                name=fn["name"]
                arg,=fn["parameters"]["required"]
                expected={"memory_read":"memory","world_query":"entity","sandbox_job":"code"}
                self.assertEqual(arg,expected[name])
                self.assertEqual(set(fn["parameters"]["properties"]),{arg})
                self.assertEqual(fn["parameters"]["properties"][arg]["type"],"string")
                self.assertFalse(fn["parameters"]["additionalProperties"])
                self.assertTrue(fn["description"])
                self.assertNotIn(f"{name}({arg})",system)
                labels.append(name)
            self.assertCountEqual(labels,["sandbox_job","memory_read","world_query"])
            self.assertIn("Shellm text protocol: one fenced Bash block",system)
            self.assertIn("sandbox_job.code",system)
            self.assertIn("raw Bash",system)
            if len(calls)==1:
                return chat(tools=[attempted,invalid])
            last=calls[-1]["messages"][-1]
            user=json.loads(last["content"])["input"][-1]
            ctx=json.loads(user["content"].split("\n",1)[1])
            if len(calls)==2:
                feedback=ctx["tool_feedback"]
                self.assertEqual((feedback["reason"],feedback["executed"]),("unknown_tool",False))
                self.assertEqual(set(feedback["allowed"]),{"memory_read","world_query","sandbox_job"})
                for untrusted in ("go_somewhere","escaped","also_forbidden",invalid["id"]):
                    self.assertNotIn(untrusted,canonical(calls[-1]))
                return chat(tools=[valid])
            self.assertNotIn("tool_feedback",ctx)
            return chat(bash("FINAL='New evidence.'"))
        async def run(j,t,g,p):
            link=HTTP(serve)
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as host:
                segment=await host.step(t)
                if link.failure:
                    raise link.failure
                self.assertEqual((segment.finish,segment.code),("local_final",0),segment)
                self.assertEqual(len(link.calls),3)
                self.assertTrue((self.native.work/"valid").is_file())
                self.assertFalse((self.native.work/"escaped").exists())
                self.assertFalse((self.native.work/"also_forbidden").exists())
                units=[row for row in g.ledger.current().values()]
                self.assertEqual([row.data["state"] for row in units],["rejected","completed","completed"])
                refs=[v["refs"] for v in units[1].data["manifest"]["included"] if v["kind"]=="tool_feedback"]
                self.assertEqual(refs,[[units[0].ref]])
                self.assertEqual(g.ledger.report()["providers"]["deepseek"]["known"]["out_tok"],249)
                self.assertFalse(g.draining)
        self.drive(run,profile=profile())

    def test_D01_M11_repeat_invalid_never_spins(self):
        async def run(j,t,g,p):
            link=HTTP([chat(tools=[call("bogus","test")]) for _ in range(2)])
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as host:
                segment=await host.step(t)
                self.assertEqual((segment.finish,segment.code),("proposal_rejected",0),segment)
                self.assertEqual(len(link.calls),2)
                self.assertFalse(j.items("action"))
                self.assertFalse(g.draining)
        self.drive(run,profile=profile())

    def test_D05_D06_C13_length_never_executes_partial_tool_or_drains(self):
        async def scenario(j,t,g,p):
            prior=call("sandbox_job","printf saved > previous")
            rejected=call("sandbox_job","printf unexpected > forbidden")
            link=HTTP([chat(tools=[prior]),chat(tools=[rejected],finish="length"),
                       chat(bash("cat previous > resumed\nFINAL='Still here.'"))])
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as host:
                stopped=await host.step(t)
                self.assertEqual((stopped.finish,stopped.code,stopped.errors),("output_limit",0,[]))
                self.assertEqual(len(link.calls),2)
                self.assertFalse(g.ledger.pending())
                self.assertEqual(len(j.items("action")),1)
                self.assertEqual((self.native.work/"previous").read_text(),"saved")
                self.assertFalse((self.native.work/"forbidden").exists())
                bill=g.ledger.report()["providers"]["deepseek"]
                self.assertEqual((bill["units"],bill["known"]["out_tok"],bill["unsettled"]),(2,166,0))
                restarted=await host.step(t)
                self.assertEqual((restarted.finish,restarted.code),("local_final",0))
                self.assertEqual(len(link.calls),3)
                self.assertNotIn(rejected["id"],canonical(link.calls[-1]))
                self.assertEqual((self.native.work/"resumed").read_text(),"saved")
        self.drive(scenario,profile=profile())


    def test_D02_D04_M13_complete_protocol_real_feedback(self):
        nonce=secrets.token_hex(12)
        title="object"+secrets.token_hex(4)
        label=secrets.token_hex(6)
        memory="reading_"+secrets.token_hex(6)
        memo=secrets.token_hex(6)
        location="parcel_"+secrets.token_hex(5)
        asking=[call("sandbox_job","cat "+location),call("memory_read",memory),
                call("world_query",title)]
        second=call("sandbox_job","printf '%s' '"+nonce+"' | rev")
        markers=[secrets.token_hex(9) for _ in range(5)]
        self.native.work.mkdir(exist_ok=True)
        (self.native.work/location).write_text(nonce)
        directory=self.native.id/"memories"
        directory.mkdir(exist_ok=True)
        (directory/(memory+".md")).write_text("---\ntype: memory\n---\n"+memo)
        with self.open() as r:
            r.propose("entity",dict(id=title,kind="new-kind",label=label))

        def mock(calls):
            turn=len(calls)
            m=calls[-1]["messages"]
            self.assertEqual(calls[-1]["model"],"deepseek-flash")
            self.assertEqual(calls[-1]["reasoning_effort"],"max")
            seen=[v["reasoning_content"] for v in m if v["role"]=="assistant"]
            self.assertEqual(seen,markers[:turn-1])
            for v in m:
                if v["role"] in ("system","user"):
                    self.assertFalse(any(tag in v["content"] for tag in markers))
            if turn==1:
                self.assertNotIn(nonce,canonical(m))
                return chat(tools=asking,opaque=markers[0])
            tool=[v for v in m if v["role"]=="tool"]
            if turn==2:
                self.assertEqual([v["tool_call_id"] for v in tool],[a["id"] for a in asking])
                self.assertEqual(json.loads(tool[0]["content"])["stdout"],nonce)
                self.assertIn(memo,tool[1]["content"])
                self.assertIn(label,tool[2]["content"])
                return chat(tools=[second],opaque=markers[1])
            if turn==3:
                self.assertEqual(tool[-1]["tool_call_id"],second["id"])
                value=json.loads(tool[-1]["content"])["stdout"].strip()
                self.assertEqual(value,nonce[::-1])
                return chat(bash("printf '%s' '"+value+"' > choice\ncat choice"),opaque=markers[2])
            self.assertEqual(turn,4)
            self.assertNotIn("tool_calls",[x for x in m if x["role"]=="assistant"][-1])
            self.assertIn(nonce[::-1],m[-1]["content"])
            return chat(bash("FINAL='留下一段未完的阅读'"),opaque=markers[3])

        async def scenario(j,t,g,p):
            link=HTTP(mock)
            a=g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as host:
                receipt=await host.step(t)
                if link.failure:
                    raise link.failure
                units=[u.data for u in g.ledger.current().values()]
                ev=[(u["state"],u["receipt"]["reason"]) for u in units]
                self.assertEqual(receipt.finish,"local_final",(ev,receipt))
                self.assertEqual(receipt.code,0,receipt)
                self.assertEqual(len(link.calls),4)
                self.assertEqual(len(units),4)
                self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],4)
                self.assertEqual((self.native.work/"choice").read_text(),nonce[::-1])
                actions=[a.data for a in j.items("action").values()]
                self.assertEqual(len(actions),6)
                self.assertTrue(all(x["state"]=="finished" for x in actions))
                self.assertEqual({x["call"] for x in actions if x["call"]},
                                 {x["id"] for x in [*asking,second]})
                study=dict(type="simulated_network",calls=a.evidence,
                           result=dict(registered=hashed(nonce),derived=hashed(nonce[::-1]),
                                       actual=hashed((self.native.work/"choice").read_text())),
                           jobs=[dict(state=x["state"],capability=x["capability"],
                                      call_hash=hashed(x["call"])) for x in actions])
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"deep-chain.json").write_text(canonical(study))
                for marker in markers:
                    self.assertNotIn(marker,canonical([units,actions,self.native.rows(),study]))
                self.assertTrue(a.transcripts)
            await a.revoke()
            self.assertFalse(a.transcripts)
        self.drive(scenario,profile=profile(),tool_seconds=20)

    def test_D05_cannot_execute_incomplete_stream(self):
        async def scenario(j,t,g,p):
            tool=call("sandbox_job","touch forbidden")
            link=HTTP([chat(tools=[tool],include=False)])
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as host:
                r=await host.step(t)
                self.assertNotEqual(r.finish,"local_final")
                self.assertEqual(len(g.ledger.pending()),1)
                self.assertEqual(len(link.calls),1)
                self.assertFalse(j.items("action"))
                self.assertFalse((self.native.work/"forbidden").exists())
        self.drive(scenario,profile=profile())
