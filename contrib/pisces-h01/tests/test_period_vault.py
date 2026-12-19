"""Operational test across the original CLI, sealed workers and successive ownership epochs."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import socket
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import Fault, Rejected, hashed
from sandbox import managed_period as managed, sealed, vault
from sandbox.period_channel import MAX_FRAME, Port
from test_dual_vault import PIN, logs, old_checkout, run


def changes(slot,seq,where):
    for record in (slot/f"checkpoints/v{seq}/private/continuity").iterdir():
        for entry in json.loads(record.read_bytes())["changes"]:
            if entry["collection"]==where:
                yield entry


class PeriodArchive(unittest.TestCase):
    def test_M01_M10_M13_C10_C13_C17_handover_recovery_and_old_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            old=old_checkout(base)/"deploy/local-run"
            slot=base/"slot"
            script=BASE/"deploy/pisces-continuity"
            def command(action):
                return run([script,"--"+action,slot],None,sealed.BASE_ENV)
            def legacy(flag):
                greeting=("A synthetic greeting from the library." if flag=="--offline-new"
                          else "A new question after returning from the library.")
                return run([old,flag,slot],{"text":greeting},sealed.BASE_ENV)
            initial=legacy("--offline-new")
            root=initial["result"]["root"]
            guard=(slot/"guard").read_bytes()
            before=logs(slot,1)
            audit=command("shadow")
            self.assertTrue(audit["ok"] and not audit["switch_approved"])
            self.assertFalse(audit["shadow"]["may_start"])
            self.assertEqual([audit["new_calls"],audit["new_effects"]],[0,0])
            self.assertEqual(logs(slot,1),before)
            with vault.locked(slot,None):
                with self.assertRaisesRegex(Fault,"writer_busy"):
                    managed.entry("offline",slot)
            entry1=command("offline")
            self.assertEqual((entry1["simulated"],entry1["executions"]),(2,2))
            self.assertEqual(entry1["new_checkpoints"],1)
            self.assertEqual(entry1["root"],root)
            self.assertEqual(logs(slot,1),before)
            self.assertTrue(logs(slot,2).startswith(before))
            with self.assertRaisesRegex(Rejected,"continuity_handover"):
                with vault.locked(slot,None):
                    self.fail()
            cannot=subprocess.run([old,"--offline-resume",slot],env=sealed.BASE_ENV,
                                  capture_output=True,input=b'{"text":"A blocked request"}',timeout=30)
            self.assertNotEqual(cannot.returncode,0)
            self.assertIn(b"inspect_interruption",cannot.stdout+cannot.stderr)
            self.assertFalse((slot/"checkpoints/v3").exists())
            slots=[x for x in changes(slot,2,"workset") if x["data"]["material"].get("open")]
            self.assertEqual(len(slots),1)
            work=slots[0]
            second=work["data"]["material"]["open"][1]
            self.assertEqual(work["data"]["material"]["page"],"海面与影子")
            replayed=command("shadow")
            self.assertEqual((replayed["owner"],replayed["shadow"]["proposed"]),("continuity",work["id"]))
            self.assertEqual(replayed["continuity_digest"],entry1["digest"])
            save=managed.save
            def crash(path,name,payload):
                if name=="sealed":
                    raise InterruptedError("archive acknowledgement lost")
                return save(path,name,payload)
            with patch.object(managed,"save",side_effect=crash):
                with self.assertRaises(InterruptedError):
                    managed.entry("offline",slot)
            self.assertTrue(logs(slot,3).startswith(logs(slot,2)))
            pending,previous=managed.latest(slot,json.loads(guard))
            self.assertEqual((len(pending),len(previous)),(1,1))
            records=pending[0]
            before_recovery=logs(slot,3)
            with self.assertRaisesRegex(Rejected,"ineligible_transition"):
                managed.entry("return-off",slot)
            with self.assertRaisesRegex(Rejected,"ineligible_transition"):
                managed.entry("offline",slot)
            self.assertFalse((slot/"checkpoints/v4").exists())
            # Lose a transport receipt. A local conclusion does not constitute a remote receipt.
            r=records/"receipt-001"
            r.rename(records/"absent")
            with self.assertRaisesRegex(Rejected,"missing_terminal"):
                managed.entry("reconcile",slot)
            (records/"absent").rename(r)
            entry2=command("reconcile")
            self.assertEqual((entry2["simulated"],entry2["executions"]),(1,1))
            self.assertEqual((entry2["generation"],entry2["epoch"]),(3,2))
            self.assertEqual(logs(slot,3),before_recovery)
            self.assertEqual(len(list(records.glob("receipt-*"))),1)
            self.assertEqual(len(list(records.glob("reservation-*"))),1)
            self.assertIn("receipt",next(x["data"] for x in changes(slot,3,"unit")
                                         if x["data"]["state"]=="completed"))
            self.assertFalse((records/"stage").exists())
            with self.assertRaisesRegex(Rejected,"no_pending_period"):
                managed.entry("reconcile",slot)
            choice=(slot/"checkpoints/v3/ids/testfish/workdir/revisited").read_text()
            self.assertEqual(choice,second)
            back=command("return-off")
            self.assertEqual(back["mode"],"off")
            self.assertEqual((slot/"guard").read_bytes(),guard)
            # V1's deterministic responder would send the identical acknowledgement
            # on identical input. Keep its repeat guard enabled after a v2 archive.
            repeat=base/"repeat"
            shutil.copytree(slot,repeat,symlinks=True)
            duplicate=subprocess.run([old,"--offline-resume",repeat],env=sealed.BASE_ENV,
                            capture_output=True,timeout=125,
                            input=b'{"text":"A synthetic greeting from the library."}')
            self.assertEqual(duplicate.returncode,4)
            self.assertEqual(json.loads(duplicate.stdout)["controller"]["category"],"chat_boundary")
            self.assertTrue((repeat/"incomplete").is_file())
            self.assertEqual(logs(repeat,3),before_recovery)
            self.assertFalse((repeat/"checkpoints/v4").exists())
            final=legacy("--offline-resume")
            self.assertEqual(final["result"]["root"],root)
            self.assertEqual(final["result"]["decision"],"replied")
            self.assertTrue(final["result"]["replay_matches"])
            self.assertTrue(logs(slot,4).startswith(before_recovery))
            self.assertEqual((slot/"checkpoints/v4/ids/testfish/workdir/revisited").read_text(),second)
            verify=command("shadow")
            self.assertEqual(verify["epoch"],2)
            self.assertEqual(verify["owner"],"compat")
            self.assertEqual(verify["root"],root)
            if "H01_EVIDENCE" in os.environ:
                dest=Path(os.environ["H01_EVIDENCE"])/"sealed-window.json"
                result=dict(synthetic=True,original=PIN,root=root,guard_unchanged=True,
                     entries=[entry1,entry2],shadow=replayed["shadow"],return_off=back,
                     successor_replayed=True,old_reader=final["result"]["decision"],
                     bytes=[len(logs(slot,n)) for n in range(1,5)],
                     prior_branch_digest=hashed(second),published_digest=hashed(choice),
                     same_thread=work["id"],after_recovery=verify["owner"],
                     forced_loss=["sealed_marker","terminal_receipt"],external_effects=0,
                     outer=[json.loads(p.read_bytes()) for p in sorted(slot.glob("v2-*/receipt-*"))])
                dest.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")

    def test_M13_outer_frame_boundary_in_utf8(self):
        async def scenario():
            a,b=socket.socketpair()
            x,y=await asyncio.gather(Port.connect(a),Port.connect(b))
            text="山"*((MAX_FRAME-200)//3)
            try:
                await asyncio.gather(x.send("ok",document=text),self.receive(y,text))
                with self.assertRaisesRegex(Rejected,"control_length"):
                    await x.send("oversized",document=text+"🌊"*100)
                x.writer.write(struct.pack("!I",MAX_FRAME+1))
                with self.assertRaisesRegex(Rejected,"control_length"):
                    await y.read()
            finally:
                await asyncio.gather(x.close(),y.close())
        asyncio.run(scenario())

    async def receive(self,y,text):
        self.assertEqual((await y.read())["document"],text)
