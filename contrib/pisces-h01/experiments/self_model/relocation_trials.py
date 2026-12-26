"""Move a synthetic stopped snapshot to a second local storage location."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest

from test_dual_vault import logs
from sandbox.vault import generation

from .restart_trials import dispatch_snapshot


def contents(root):
    inventory = {}
    for path in root.rglob("*"):
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            identity = str(path.readlink())
        elif stat.S_ISREG(mode):
            identity = sha256(path.read_bytes()).hexdigest()
        elif stat.S_ISDIR(mode):
            identity = None
        else:
            raise ValueError("unexpected snapshot member")
        inventory[path.relative_to(root).as_posix()] = (mode, identity)
    return inventory


class StoppedRelocation(unittest.TestCase):
    def relocate(self, arm, destination_parent):
        evidence = Path(os.environ["PISCES_SELF_TRACE"])
        with (
            tempfile.TemporaryDirectory(prefix="relocation-source.", dir="/tmp") as source_path,
            tempfile.TemporaryDirectory(prefix="relocation-target.", dir=destination_parent) as destination_path,
        ):
            old = Path(source_path) / "slot"
            new = Path(destination_path) / "slot"
            original = dispatch_snapshot(old, "initial", create=True)
            prefix = logs(old, 1)
            before = dispatch_snapshot(old, "inspect")
            archive = contents(old)
            first_generation = contents(old/"checkpoints/v1")
            source_device = old.stat().st_dev
            shutil.move(old, new)
            moved = dict(source_device=source_device, target_device=new.stat().st_dev,
                         old_absent=not os.path.lexists(old),
                         generations=generation(new/"checkpoints"),
                         inventory_matches=contents(new)==archive,
                         prefix_matches=logs(new, 1)==prefix)

            inspected = dispatch_snapshot(new, "inspect")
            inspection_preserved_archive = contents(new) == archive
            restored = dispatch_snapshot(new, "restore", original)
            final = dispatch_snapshot(new, "inspect")
            persisted = dict(old_absent=not os.path.lexists(old),
                             first_generation_preserved=contents(new/"checkpoints/v1")==first_generation,
                             log_prefix_preserved=logs(new, 2).startswith(prefix),
                             generations=generation(new/"checkpoints"))
        row = dict(arm=arm, original=original, before_move=before, moved=moved, inspected=inspected,
                   inspection_preserved_archive=inspection_preserved_archive,
                   restored=restored, final=final, persisted=persisted, external_model_calls=0)
        with evidence.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def test_same_filesystem(self):
        self.relocate("same_filesystem", "/tmp")

    def test_cross_filesystem(self):
        self.relocate("cross_filesystem", Path(os.environ["PISCES_SELF_TRACE"]).parent)
