"""An ongoing wake after a provider rollover, with actual staged shell effects."""
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01.codec import canonical
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_managed_native import bash


class Continuation(AsyncCase):
    def test_D04_C13_compound_bash_survives_without_private_history(self):
        name="log-"+secrets.token_hex(6)+".md"
        mid="entry"+secrets.token_hex(6)
        hidden=secrets.token_hex(8)*2410
        script="printf '%s' '"+mid+"' >> "+name+"\nprintf 'updated'"
        seen={}
        def serve(calls):
            if len(calls)==1:
                return chat(tools=[call("sandbox_job",script)],opaque=hidden)
            msgs=calls[-1]["messages"]
            captured=json.loads(msgs[-1]["content"])["input"]
            data=json.loads(captured[-1]["content"].split("\n",1)[1])
            prior=data.get("current_wake",{})
            steps=captured[:-1]
            seen.update(cold=len(msgs)==2,observation="updated" in steps[-1]["content"],
                        source=any(item["role"]=="assistant" and script in item["content"]
                                   for item in steps),
                        leaked=hidden in canonical(msgs),count=prior.get("actions_so_far"),
                        effect=any(r["effects"]>0 and r["exit"]==0 for r in prior.get("recent",[])))
            if seen["source"] and seen["effect"] and seen["count"]==1:
                return chat(bash("cat "+name+" > recovered\nFINAL='Read back the saved line.'"))
            return chat(bash("FINAL='Insufficient information.'"))
        async def run(j,t,g,p):
            wire=HTTP(serve)
            g.providers["deepseek"]=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as host:
                r=await host.step(t)
                if wire.failure:raise wire.failure
                self.assertEqual(len(wire.calls),2)
                self.assertEqual(r.finish,"local_final")
                self.assertFalse(seen["leaked"])
                self.assertNotIn(hidden,canonical(self.native.rows()))
                self.assertEqual((self.native.work/name).read_text(),mid)
                target=self.native.work/"recovered"
                seen["next_action"]=target.is_file() and target.read_text()==mid
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"compound.json").write_text(canonical(seen))
                self.assertTrue(seen["cold"] and seen["source"] and seen["observation"],seen)
                self.assertEqual(seen["count"],1)
                self.assertTrue(seen["effect"] and seen["next_action"],seen)
                native=[x for x in self.native.rows("reasoning") if x.get("cmd")==script]
                self.assertEqual(len(native),1)
                output,=[x for x in self.native.rows("shell-output") if x.get("tool")]
                self.assertEqual(native[0]["action_ref"],output["action_ref"])
                self.assertNotIn("thought",native[0])
        self.drive(run,calls=3,profile=profile(calls=3,max_input=32768),tool_seconds=20)
