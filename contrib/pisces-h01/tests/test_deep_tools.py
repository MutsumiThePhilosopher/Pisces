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
