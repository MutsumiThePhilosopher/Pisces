"""Rehearse private rollback on a genuine synthetic pre-continuity identity."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import Rejected
from sandbox import compat_history,managed_period,night_review,sealed,vault
from test_dual_vault import old_checkout,run
from test_period_mail import private_log


class SameIdentity(unittest.TestCase):
    def test_M10_M13_C17_private_return_preserves_new_receipts_and_two_classic_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp).resolve()
            slot=parent/"sample"
            original=old_checkout(parent)/"deploy"
            seed=subprocess.run([original/"pisces-night","--offline",slot,"--once"],
                    env=sealed.BASE_ENV,capture_output=True,timeout=125,input=b"One island. Two paths.")
            self.assertEqual(seed.returncode,0,seed.stdout[-220:])
            guard=(slot/"guard").read_bytes()
            before=private_log(slot,1)
            def cli(action):
                return run([BASE/"deploy/pisces-continuity","--"+action,slot],None,sealed.BASE_ENV)
            self.assertEqual(cli("extend-archive")["existing"],1)
            trial=cli("offline-paired")
            root=trial["root"]
            second=private_log(slot,2)
            self.assertTrue(second.startswith(before))
            self.assertEqual(trial["mail"]["simulated"],4)
            self.assertEqual(cli("check-return")["new_calls"],0)
            self.assertTrue((slot/"continuity.owner").exists())
            folder,=slot.glob("v2-*")
            self.assertGreater(compat_history.last_seal(slot),(folder/"sealed").stat().st_mtime)
            target=next(folder.glob("mail-receipt-*"))
            saved=target.read_bytes()
            missing=folder/"missing"
            target.rename(missing)
            with self.assertRaisesRegex(Rejected,"mail_unsettled"):
                managed_period.entry("return-off",str(slot))
            self.assertTrue((slot/"incomplete").exists())
            missing.rename(target)
            def lose_ack(*args):
                raise InterruptedError("loss after return authorization")
            with patch.object(managed_period,"restore_owner",lose_ack):
                with self.assertRaises(InterruptedError):
                    managed_period.entry("return-off",str(slot))
            self.assertTrue((slot/"continuity.owner").exists())
            ack=cli("reconcile")
            self.assertEqual(ack["mode"],"off")
            self.assertFalse((slot/"incomplete").exists())
            self.assertEqual((slot/"guard").read_bytes(),guard)
            unsupported=subprocess.run([original/"pisces-wake","--offline-follow",slot],
                           env=sealed.BASE_ENV,timeout=45,capture_output=True)
            self.assertNotEqual(unsupported.returncode,0)
            self.assertFalse((slot/"checkpoints/v3").exists())
            self.assertFalse((slot/"incomplete").exists())
            cli("preflight")
            def classic(exe,flag,data=None):
                return run([BASE/"deploy"/exe,flag,slot],data,sealed.BASE_ENV)
            resumed=classic("local-run","--offline-dialog",{"text":"Is either path open?"})
            self.assertEqual(resumed["result"]["root"],root)
            self.assertTrue(resumed["result"]["replay_matches"])
            self.assertTrue(private_log(slot,3).startswith(second))
            latest=classic("pisces-wake","--offline-follow")
            self.assertEqual(latest["checkpoint"],4)
            self.assertTrue(private_log(slot,4).startswith(private_log(slot,3)))
            self.assertEqual(target.read_bytes(),saved)
            self.assertEqual(private_log(slot,2),second)
            self.assertEqual(private_log(slot,1),before)
            self.assertEqual(vault.classic_limit(slot),96)
            review=night_review.review(str(slot),True,measured=True)
            checked=review["reconciled"]
            self.assertEqual(checked["continuity_periods"],1)
            self.assertEqual(checked["continuity_calls"],trial["simulated"])
            self.assertEqual((checked["dialogs"],checked["follows"]),(1,1))
            self.assertEqual(len(checked["measurements"]),4)
            self.assertEqual(checked["measurements"][1]["kind"],"continuity")
            audit=cli("shadow")
            self.assertEqual(audit["generation"],4)
            self.assertEqual(audit["root"],root)
            self.assertEqual(audit["owner"],"compat")
            self.assertTrue(audit["ready"])
            self.assertEqual(audit["new_calls"]+audit["new_effects"],0)
            if os.getenv("H01_EVIDENCE"):
                path=Path(os.environ["H01_EVIDENCE"])/"private-rollback.json"
                path.write_text(json.dumps(dict(mode="synthetic",charged=0,real_messages=0,
                   owner=audit["owner"],same_root=True,same_guard=True,old_unsafe_cli_blocked=True,
                   new_receipts_retained=True,steps=[r["kind"] for r in checked["measurements"]],
                   calls=checked["continuity_calls"],simulated_posts=trial["mail"]["simulated"],
                   measured_calls=[r["native"]["calls"]+r["auxiliary"]["calls"]
                                   for r in checked["measurements"]],generation=audit["generation"],
                   rollback=ack,authorization_expired=True),sort_keys=True,indent=2)+"\n")
