"""The bounded single-turn compatibility client without live credentials or traffic."""
import json
import os
from pathlib import Path
import runpy

from native import BASE
from continuity_fixture import AsyncCase, invoke
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.compat import Ephemeral


class LegacyService(AsyncCase):
    def test_M13_C14_C18_real_ephemeral_native_and_oversize_denial(self):
        async def check(j,t,g,p):
            probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
            receiver=g.providers["codex"]=Ephemeral(g.grant,probe,None)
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
                self.assertEqual(len(j.items("action")),2)
                if os.environ.get("H01_EVIDENCE"):
                    report=dict(simulated=True,stopped_after=True,calls=len(rows),results=[
                       dict(state=x["state"],inactivity_ms=x["inactivity_ms"],receive=x["receive"],
                            elapsed_ms=x["elapsed_ms"],receipt=x["receipt"]) for x in rows])
                    dest=Path(os.environ["H01_EVIDENCE"])/"v2-ephemeral.json"
                    dest.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
        self.drive(check,inactivity_ms=300000,options=dict(workspace=True))
