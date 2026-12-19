"""One private guard can opt into more archives. A storage grant cannot start execution."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from native import BASE
from pisces_h01.codec import Fault, Rejected
from sandbox import archive_policy as policy, managed_period as managed, sealed, vault
from test_dual_vault import run
from test_period_mail import private_log


class Capacity(unittest.TestCase):
    def test_M10_C17_storage_guard_and_legacy_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"one"
            original=subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                     env=sealed.BASE_ENV,input=b"A small shelf.",capture_output=True,timeout=125)
            self.assertEqual(original.returncode,0,original.stdout[-220:])
            guard=(slot/"guard").read_bytes()
            info=json.loads(guard)
            self.assertEqual(policy.limit(slot,info),48)
            def launch(action):
                return run([BASE/"deploy/pisces-continuity","--"+action,slot],None,sealed.BASE_ENV)
            with vault.locked(str(slot),info["profile"]):
                with self.assertRaisesRegex(Fault,"writer_busy"):
                    managed.entry("extend-archive",str(slot))
            self.assertFalse((slot/policy.POLICY).exists())
            # Same stopped synthetic HOME copied to exercise numbering, not 48 simulated experiences.
            folder=slot/"checkpoints"
            log=private_log(slot,1)
            for n in range(2,49):
                shutil.copytree(folder/"v1",folder/("v"+str(n)),symlinks=True)
            check=launch("shadow")
            self.assertEqual(check["remaining_snapshots"],0)
            result=launch("extend-archive")
            self.assertEqual(result["calls"]+result["effects"]+result["deleted"],0)
            self.assertEqual((result["existing"],result["limit"],result["remaining"]),(48,96,48))
            self.assertFalse(result["started"] or result["automatic_resume"])
            self.assertEqual((slot/"guard").read_bytes(),guard)
            self.assertEqual(launch("extend-archive")["previous"],96)
            self.assertFalse((slot/"continuity.owner").exists())
            self.assertEqual(vault.WAKE_CHECKPOINTS,48)
            second=base/"other"
            with vault.locked(str(second),info["profile"],create=True) as (dest,another):
                (base/"other.interval").mkdir(mode=0o700)
                self.assertEqual(policy.limit(dest,another),48)
                shutil.copy2(slot/policy.POLICY,dest/policy.POLICY)
                with self.assertRaisesRegex(Rejected,"capacity_scope"):
                    policy.limit(dest,another)
            stage=base/"stage"
            shutil.copytree(folder/"v48",stage,symlinks=True)
            self.assertEqual(managed.execute(stage,slot,info,"save",generation=48)["generation"],49)
            self.assertEqual(vault.generation(folder,96),49)
            status=launch("preflight")
            self.assertEqual(status["capacity"],96)
            self.assertEqual(status["remaining_snapshots"],47)
            self.assertEqual(status["continuity_digest"],check["continuity_digest"])
            self.assertEqual(status["prefix"],check["prefix"])
            self.assertEqual(private_log(slot,49),log)
            self.assertTrue(all(private_log(slot,x)==log for x in range(1,49)))
            scratch=base/"scratch"
            managed.provision(scratch)
            restored=managed.execute(scratch,slot,info,"restore",generation=49,
                        prefix=status["prefix"],state=status["continuity_digest"],root=status["root"])
            self.assertEqual(restored["root"],check["root"])
            for i in range(50,97):
                (folder/f"v{i}").mkdir()
            self.assertEqual(vault.generation(folder,policy.limit(slot,info)),96)
            (folder/"v97").mkdir()
            with self.assertRaisesRegex(Rejected,"incomplete_checkpoint"):
                vault.generation(folder,policy.limit(slot,info))
