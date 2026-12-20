"""The bounded single-turn compatibility client without live credentials or traffic."""
import json
import os
from pathlib import Path
import runpy

from native import BASE
from continuity_fixture import AsyncCase, invoke
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.compat import Ephemeral,render


class LegacyService(AsyncCase):
    def test_M13_C14_C18_real_ephemeral_native_and_oversize_denial(self):
        async def check(j,t,g,p):
            probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
            captured=[]
            class Observed(Ephemeral):
                async def run(self,packet,activity):
                    result=await super().run(packet,activity)
                    if result.state=="completed":
                        system,body=render(packet,g.grant,False)
                        captured.append(dict(system=system,input=json.loads(body)))
                    return result
            g.providers["codex"]=Observed(g.grant,probe,None)
            outcome=await g.submit(invoke(t))
            self.assertFalse(outcome.usable)
            self.assertEqual(outcome.receipt.reason,"private_prompt")
            self.assertFalse(j.get("unit",outcome.id).data.get("presented"))
            async with Host(g,self.native) as h:
                run=await h.step(t)
                rows=[j.get("unit",u).data for u in run.units]
                self.assertTrue(rows)
                self.assertEqual(run.finish,"local_final",[(x["role"],x["state"],x["receipt"]["reason"])
                                                           for x in rows])
                self.assertEqual([x["role"] for x in rows],["monolith"]*2)
                self.assertEqual((self.native.work/"compat").read_text(),"echo.世界")
                for unit in rows:
                    self.assertEqual((unit["receive"],unit["inactivity_ms"]),(10000,300000))
                    self.assertEqual(unit["receipt"]["effort"],"max")
                    self.assertEqual(unit["receipt"]["usage"]["in_tok"],13)
                    self.assertEqual(unit["receipt"]["retries"],0)
                    self.assertIsNotNone(unit["receipt"]["first_ms"])
                    self.assertIsNotNone(unit["presented"])
                self.assertFalse(p.calls)
                self.assertEqual(len(captured),2)
                self.assertIn("[Pisces continuity data]",captured[0]["input"][-1]["content"])
                self.assertTrue(all("10000 output tokens" not in c["system"] and
                    json.loads(c["input"][-1]["content"].split("\n",1)[1])["conditions"]["receive"]==10000
                    for c in captured))
                self.assertEqual(captured[0]["system"],captured[1]["system"])
                self.assertEqual(g.grant.purpose,"synthetic")
                self.assertEqual(len(j.items("action")),2)
                if os.environ.get("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"synthetic-terra-inputs.json").write_text(
                        json.dumps(dict(simulated=True,external=False,prompts=captured),
                                   ensure_ascii=False,indent=2,sort_keys=True)+"\n")
                    report=dict(simulated=True,stopped_after=True,calls=len(rows),results=[
                       dict(state=x["state"],inactivity_ms=x["inactivity_ms"],receive=x["receive"],
                            elapsed_ms=x["elapsed_ms"],receipt=x["receipt"]) for x in rows])
                    dest=Path(os.environ["H01_EVIDENCE"])/"v2-ephemeral.json"
                    dest.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
        self.drive(check,inactivity_ms=300000,options=dict(workspace=True))
