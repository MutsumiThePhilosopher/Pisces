"""M1/M7. Start on the pinned GPT-compatible baseline and finish on its old reader."""
import json
from pathlib import Path
import secrets
import subprocess
import tarfile
import tempfile
import unittest

from native import BASE
from pisces_h01.codec import canonical
from sandbox import sealed, vault

PIN = "94d2c670024983debfaa21b6bff3812d1bf9accb"


def old_checkout(d):
    archive = d/"baseline.tar"
    subprocess.run(["git", "-C", BASE.parents[1], "archive", "-o", archive, PIN], check=True,
                   env={"PATH": "/usr/bin:/bin", "HOME": str(d), "GIT_NO_REPLACE_OBJECTS": "1"})
    old = d/"original"
    with tarfile.open(archive) as tf:
        tf.extractall(old, filter="data")
    return old/"contrib/pisces-h01"


def run(cmd, request, env):
    p = subprocess.run(cmd, input=canonical(request).encode() if request else b"", env=env,
                       capture_output=True, timeout=125)
    if p.returncode:
        raise AssertionError((p.returncode, p.stderr[-400:], p.stdout[-240:]))
    return json.loads(p.stdout) if p.stdout else {}


def logs(slot, n):
    return next((slot/f"checkpoints/v{n}/ids/testfish/trajectories").glob("*/trajectory.jsonl")).read_bytes()


class Migration(unittest.TestCase):
    def test_M01_M10_C17_real_guard_same_history_three_restores_and_old_conversation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            slot = d/"slot"
            cmd = old_checkout(d)/"deploy/local-run"
            info = run([cmd, "--offline-new", slot], {"text": "A synthetic lab greeting."}, sealed.BASE_ENV)
            guard_bytes = (slot/"guard").read_bytes()
            root = info["result"]["root"]
            previous = logs(slot, 1)
            token = secrets.token_hex(10)
            for n in range(1, 5):
                with vault.locked(slot, None) as (_, guard), sealed.scratch(slot) as (home, data):
                    ctl = sealed.controller(home, "local-resume", checkpoints=data)
                    env = dict(sealed.BASE_ENV, HOME=str(home), TMPDIR="/tmp")
                    worker = ctl[:ctl.index(str(sealed.PROGRAM))]+[
                        "/repo/contrib/pisces-h01/tests/continuity_restore.py"]
                    params = {"guard": guard}
                    if n == 1:
                        params.update(alternatives=["old view", token])
                    elif n == 4:
                        params.update(inspect=True)
                    else:
                        params.update(thread=tid)
                    report = run(worker, params, env)
                    self.assertEqual(report["root"], root)
                    self.assertEqual(report["epoch"], min(n, 3))
                    if n == 4:
                        self.assertTrue(report["ready"])
                        self.assertEqual(report["new_calls"], 0)
                        self.assertEqual(report["continuity_digest"], digest)
                        self.assertEqual(report["generation"], 4)
                        break
                    if n == 1:
                        tid = report["thread"]
                    else:
                        self.assertEqual(report["thread"], tid)
                        self.assertEqual(report["note"].count(token), n-1)
                    digest = report["digest"]
                    run(sealed.controller(home, "local-resume", checkpoints=data, save=True), None, env)
                self.assertEqual(previous, logs(slot, n))
                self.assertTrue(logs(slot, n+1).startswith(previous))
                previous = logs(slot, n+1)
            last = run([cmd, "--offline-resume", slot],
                       {"text": "A new synthetic message after returning."}, sealed.BASE_ENV)
            self.assertEqual(last["result"]["root"], root)
            self.assertEqual(last["result"]["decision"], "replied")
            self.assertEqual(guard_bytes, (slot/"guard").read_bytes())
            self.assertTrue(logs(slot, 5).startswith(previous))
            self.assertTrue(last["result"]["replay_matches"])
            self.assertEqual(last["provider_turns"], 0)
