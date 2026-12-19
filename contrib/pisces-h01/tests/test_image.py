"""Separate per-image and checkpoint-count approvals. Never use a real slot."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from native import BASE
from pisces_h01.codec import Fault,Rejected
from sandbox import archive_policy as policy,managed_period as owner,sealed,vault
from test_dual_vault import run
from test_period_mail import private_log


class Image(unittest.TestCase):
    def test_C17_M10_capacity_does_not_grant_computation_and_survives_classic_return(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()/"archive"
            init=subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                env=sealed.BASE_ENV,input=b"One letter, two stories.",capture_output=True,timeout=125)
            self.assertEqual(init.returncode,0)
            def invoke(name):
                return run([BASE/"deploy/pisces-continuity","--"+name,slot],None,sealed.BASE_ENV)
            untouched=(slot/"guard").read_bytes()
            guard=json.loads(untouched)
            before=private_log(slot,1)
            self.assertFalse(invoke("preflight")["wide_archive"])
            with self.assertRaisesRegex(Rejected,"image_scope"):
                owner.entry("extend-image",str(slot))
            self.assertEqual(invoke("extend-archive")["limit"],96)
            first=invoke("offline-paired")
            latest=private_log(slot,2)
            with vault.locked(str(slot),None,continuity=True):
                with self.assertRaisesRegex(Fault,"writer_busy"):
                    owner.entry("extend-image",str(slot))
            self.assertFalse(policy.image(slot))
            event=invoke("extend-image")
            self.assertFalse(event["started"] or event["automatic_resume"] or event["already"])
            self.assertEqual(event["new_checkpoints"]+event["effects"]+event["calls"]+event["deleted"],0)
            self.assertEqual((event["limit"],event["files"],event["bytes"]),(96,65536,256*1024**2))
            self.assertTrue(invoke("extend-image")["already"])
            status=invoke("preflight")
            self.assertTrue(status["wide_archive"])
            self.assertEqual((status["generation"],status["root"]),(2,first["root"]))
            self.assertTrue(policy.image(slot,guard))
            self.assertEqual(private_log(slot,2),latest)
            self.assertTrue(invoke("check-return")["ready"])
            self.assertEqual(invoke("return-off")["mode"],"off")
            resumed=run([BASE/"deploy/pisces-wake","--offline-follow",slot],None,sealed.BASE_ENV)
            self.assertEqual(resumed["checkpoint"],3)
            self.assertTrue(private_log(slot,3).startswith(latest))
            self.assertEqual(private_log(slot,1),before)
            self.assertEqual((slot/"guard").read_bytes(),untouched)
            other=slot.parent/"other"
            with vault.locked(str(other),guard["profile"],create=True) as (b,h):
                (slot.parent/"other.interval").mkdir(mode=0o700)
                (b/"checkpoints/v1").mkdir()
                policy.approve(b,h)
                self.assertFalse(policy.image(b,h))
                shutil.copy2(slot/policy.IMAGE,b/policy.IMAGE)
                with self.assertRaisesRegex(Rejected,"image_scope"):
                    policy.image(b,h)
            path=slot/policy.IMAGE
            data=json.loads(path.read_bytes())
            path.write_text(json.dumps(dict(data,files=65536.0)))
            with self.assertRaisesRegex(Rejected,"image_scope"):
                policy.image(slot,guard)

    def test_C17_M10_actual_entry_and_byte_limits_are_per_slot(self):
        self.assertEqual((vault.MAX_FILES,vault.MAX_BYTES),(8192,64*1024**2))
        with TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            def new(name):
                d=base/name
                d.mkdir(mode=0o700)
                return d
            src=new("many")
            with self.assertRaisesRegex(Rejected,"private_slot_only"):
                vault._copy(src,new("no"),wide=True)
            for n in range(8193):
                (src/str(n)).touch(mode=0o600)
            with self.assertRaisesRegex(Rejected,"checkpoint_files"):
                vault._copy(src,new("small"),personal=True)
            self.assertEqual(vault._copy(src,new("wide"),personal=True,wide=True),(8193,0))
            oversize=new("large")
            file=oversize/"record"
            with file.open("xb") as f:
                f.truncate(vault.MAX_BYTES+1)
            with self.assertRaisesRegex(Rejected,"checkpoint_size"):
                vault._copy(oversize,new("default"),personal=True)
            self.assertEqual(vault._copy(oversize,new("large-wide"),personal=True,wide=True),(1,vault.MAX_BYTES+1))
            with file.open("wb") as f:
                f.truncate(policy.IMAGE_BYTES+1)
            with self.assertRaisesRegex(Rejected,"checkpoint_size"):
                vault._copy(oversize,new("beyond"),personal=True,wide=True)
            bad=new("link")
            (bad/"target").symlink_to(file)
            with self.assertRaisesRegex(Rejected,"checkpoint_link"):
                vault._copy(bad,new("links"),personal=True,wide=True)
