"""Controls reached through a separate invocation during a real sealed grant."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import hashed
from pisces_h01.continuity.ledger import bound_receipt
from sandbox import managed_period as owner, sealed
from test_dual_vault import logs,old_checkout,run
from test_managed_native import bash


class During(unittest.TestCase):
    def exercise(self, op):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            slot=root/"slot"
            old=old_checkout(root)/"deploy/local-run"
            run([old,"--offline-new",slot],{"text":"A first reading."},sealed.BASE_ENV)
            prefix=logs(slot,1)
            cli=BASE/"deploy/pisces-continuity"
            def ask(command):
                return run([cli,"--"+command,slot],None,sealed.BASE_ENV)
            self.assertEqual(ask("status")["owner"],"compat")
            called=[]
            async def respond(provider,packet,activity):
                activity.sending()
                called.append(packet.envelope["request"])
                self.assertEqual(len(called),1)
                await activity.present(hashed(packet.envelope["request"]))
                self.assertTrue(activity.progress(called[0],"output_tokens",1))
                self.assertFalse(activity.progress(called[0],"output_tokens",1))
                if op!="format":
                    from monitor.readout import Readout
                    view=Readout(str(slot))
                    for _ in range(60):
                        poll=await asyncio.to_thread(ask,"status")
                        if poll["computing"]:
                            break
                        await asyncio.sleep(.08)
                    self.assertTrue(poll["active"] and poll["computing"] and poll["progress"])
                    self.assertEqual((poll["reserved"],poll["metered"],poll["unresolved"]),(1,0,1))
                    self.assertIsNone(poll["usage"]["out_tok"])
                    self.assertFalse(poll["archived"])
                    ui=json.loads(await asyncio.to_thread(view.snapshot))
                    self.assertEqual((ui["role"],ui["work"]["kind"]),("monolith","wake"))
                    self.assertFalse(ui["rows"])
                    receipt=await asyncio.to_thread(ask,op)
                    self.assertTrue(receipt["requested"])
                    self.assertFalse(receipt["stopped"])
                    for _ in range(100):
                        if activity.gate.draining or activity.stopped:
                            break
                        await asyncio.sleep(.02)
                    if op=="drain":
                        self.assertTrue(activity.gate.draining)
                        self.assertFalse(activity.stopped)
                    else:
                        self.assertTrue(activity.stopped)
                return bound_receipt(packet,"completed",effective="max",activity="f",
                    usage=dict(in_tok=30,out_tok=20,think_tok=5),
                    response=("" if op=="format" else bash("printf checked > during\nFINAL='rest'")))
            with patch.object(owner.Codex,"run",respond):
                result=owner.entry("offline",slot)
            self.assertEqual(len(called),1)
            self.assertEqual(result["simulated"],1)
            self.assertTrue(result["replay_matches"])
            self.assertTrue(logs(slot,2).startswith(prefix))
            folder,=slot.glob("v2-*")
            row=owner.read(folder/"receipt-001")
            self.assertEqual(row["state"],"rejected" if op=="format" else "completed")
            self.assertFalse((folder/"stage").exists())
            self.assertEqual((slot/"checkpoints/v2/ids/testfish/workdir/during").exists(),op=="drain")
            self.assertEqual(result["executions"],int(op=="drain"))
            if op=="drain":
                self.assertEqual(result["reason"],"drain")
            for deny in ("halt","drain"):
                closed=subprocess.run([cli,"--"+deny,slot],env=sealed.BASE_ENV,
                                      capture_output=True,timeout=10)
                self.assertEqual(closed.returncode,4)
                self.assertIn(b"no_active_period",closed.stderr)
            self.assertFalse((slot/"continuity-control/stop").exists())
            self.assertFalse((slot/"continuity-control/drain").exists())
            self.assertFalse((slot/"checkpoints/v3").exists())
            if os.getenv("H01_EVIDENCE"):
                out=Path(os.environ["H01_EVIDENCE"])/("foreground-"+op+".json")
                out.write_text(json.dumps(dict(result=result,terminal=row["state"],
                    owner_scope="synthetic",blocked_reuse=True),sort_keys=True,indent=2)+"\n")

    def test_C13_M07_live_drain_and_cli(self):
        self.exercise("drain")

    def test_C13_M07_live_halt_and_no_late_effect(self):
        self.exercise("halt")

    def test_C14_M13_same_receipt_for_rejected_response(self):
        self.exercise("format")
