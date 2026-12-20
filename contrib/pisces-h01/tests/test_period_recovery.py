"""Crash boundary between the internal composition grant and the outer model reservation."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import Rejected,hashed
from sandbox import managed_period as owner,period_status,sealed,slack_api,vault
from test_dual_vault import run,old_checkout
from test_period_mail import private_log


class Closure(unittest.TestCase):
    def test_M05_M11_outer_snapshot_accepts_only_the_attested_save_mount(self):
        from uuid import uuid4
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            ident=str(uuid4())
            period=base/("v2-"+ident)
            with patch.object(owner.period_service,"parent",return_value=True), \
                 patch.object(owner.period_service,"snapshot",return_value={}) as save, \
                 patch.object(owner,"receipts",return_value=({},{"recovery":{}})) as proof:
                owner.execute(period/"recovered",base,{},"save")
                save.assert_called_once_with("save",base,ident)
                for name,op in (("stage","save"),("recovered","restore"),("other","save")):
                    with self.assertRaises(Rejected):
                        owner.execute(period/name,base,{},op)
                proof.return_value=({},{})
                with self.assertRaises(Rejected):
                    owner.execute(period/"recovered",base,{},"save")
                owner.execute(period/"stage",base,{},"save")
                owner.execute(period/"stage",base,{},"restore")
                self.assertEqual(save.call_count,3)

    def test_M05_M06_M10_M11_refusal_is_not_an_unknown_remote_call(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d).resolve()
            slot=folder/"stage"
            exe=BASE/"deploy/pisces-continuity"
            legacy=old_checkout(folder)/"deploy/pisces-night"
            p=subprocess.run([legacy,"--offline",slot,"--once"],input=b"Two chapters",capture_output=True,
                             timeout=140,env=sealed.BASE_ENV)
            self.assertEqual(p.returncode,0,p.stderr[-300:])
            original=private_log(slot,1)
            def invoke(op):
                return run([exe,"--"+op,slot],None,sealed.BASE_ENV)
            original_store=owner.offline_store
            counter=[]
            def simulated(p,stack):
                store=original_store(p,stack)
                base=store.rpc
                def rpc(token,method,data):
                    if method=="auth.test":
                        counter.append(True)
                        if len(counter)==3:
                            period_status.control(str(slot),"drain")
                            raise Rejected("slack_disabled")
                    return base(token,method,data)
                store.rpc=rpc
                return store
            with patch.object(owner,"offline_store",simulated):
                with self.assertRaises((Rejected,asyncio.IncompleteReadError)):
                    owner.entry("offline-paired",str(slot))
            path,=slot.glob("v2-*")
            self.assertGreaterEqual(len(counter),3)
            self.assertFalse((path/"drained").exists())
            self.assertFalse(list(path.glob("mail-attempt-*")))
            self.assertTrue((path/"stage").is_dir())
            edge=path/"mail-edge"
            self.assertEqual(edge.read_bytes(),b"")
            edge.write_bytes(b"unexplained")
            with self.assertRaisesRegex(Rejected,"invalid_mail_edge"):
                owner.entry("verify-closed",str(slot))
            edge.write_bytes(b"")
            state=invoke("verify-closed")
            self.assertEqual(state["unsubmitted"],1)
            self.assertEqual(state["new_calls"],0)
            self.assertFalse((slot/"checkpoints/v2").exists())
            self.assertFalse((path/"recovered").exists())
            self.assertTrue(invoke("seal-closed")["interrupted"])
            check=invoke("preflight")
            self.assertTrue(check["ready"])
            self.assertEqual(check["generation"],2)
            self.assertTrue(private_log(slot,2).startswith(original))
            self.assertEqual(private_log(slot,1),original)
            self.assertTrue((path/"stage").is_dir())
            self.assertEqual(len(list(path.glob("receipt-*"))),0)
            self.assertEqual(len(list(path.glob("reservation-*"))),0)
            self.assertEqual(invoke("status")["metered"],0)
            self.assertTrue(invoke("check-return")["ready"])
            with self.assertRaises(Rejected):
                owner.entry("seal-closed",str(slot))
