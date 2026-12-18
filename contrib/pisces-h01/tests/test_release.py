"""Deploy a clean local commit, verify it, and perform a reversible single-step trial."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from native import BASE, UPSTREAM


class Release(unittest.TestCase):
    def test_T01_T09_T12_release_step_and_disable(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            work = d / "scratch"
            repo, release = d / "git", d / "release"
            env = dict(PATH="/usr/bin:/bin", HOME=str(d), LANG="C.UTF-8",
                       GIT_CONFIG_NOSYSTEM="1", HEADLONG_H01_CONTROL=str(work / "private"))
            command = dict(env=env, cwd=d, capture_output=True, timeout=100, text=True)
            subprocess.run(["git", "clone", "-q", "--no-local", "--single-branch",
                            BASE.parents[1], repo], **command, check=True)
            head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], check=True,
                                  **command).stdout.strip()

            def invoke(*args, rc=0, data=None):
                p = subprocess.run(args, input=json.dumps(data) if data else "", **command)
                self.assertEqual(p.returncode, rc, (args[0], p.stderr[-300:]))
                if rc == 0:
                    return json.loads(p.stdout)

            base = release / "contrib/pisces-h01"
            deploy = repo / "contrib/pisces-h01/deploy/install"
            info = invoke(deploy, release, "--commit", head)
            self.assertEqual(info["upstream"], UPSTREAM)
            self.assertFalse(info["started"])
            self.assertTrue(info["verified"])
            self.assertFalse((release / ".git").exists())
            invoke(deploy, release, rc=2)
            verify = (base / "deploy/install", "--verify", release, "--commit", head)
            self.assertEqual(invoke(*verify), info)
            lab = base / "admin/headlong-h01-lab"
            admin = base / "admin/headlong-h01-control"
            cli = base / "bin/pisces-h01"
            self.assertTrue(invoke(lab, "preflight")["isolated_blocks"])
            identity = invoke(lab, "init", work)
            self.assertFalse(identity["started"])
            invoke(lab, "init", work, rc=2)
            invoke(lab, "step", work, rc=2)
            invoke(admin, "enable")
            invoke(lab, "step", work, rc=2)
            invoke(admin, "offline-budget", data=dict(max_calls=5, max_seconds=120, max_output=512))
            invoke(admin, "sync")
            self.assertTrue(invoke(cli, "doctor")["runtime_ready"])
            invoke(admin, "signal", data=dict(topic="input", obj="flag", outcome="on"))
            receipt = invoke(lab, "step", work)
            self.assertTrue(receipt["ok"])
            self.assertFalse(receipt["started_dispatcher"])
            self.assertEqual(len(receipt["runs"]), 1)
            self.assertEqual(receipt["shell_exits"], [0])
            self.assertEqual(len(receipt["context_receipts"]), 1)
            self.assertEqual(receipt["budget"]["calls_used"], 1)
            before = invoke(cli, "replay")
            invoke(admin, "pause")
            self.assertFalse(invoke(cli, "doctor")["runtime_ready"])
            invoke(lab, "step", work, rc=2)
            self.assertFalse(invoke(admin, "disable")["enabled"])
            invoke(lab, "step", work, rc=2)
            self.assertEqual(invoke(cli, "replay")["digest"], before["digest"])
            self.assertEqual(invoke(*verify), info)
            self.assertFalse((Path(identity["identity"]) / "run/dispatcher.pid").exists())
            (base / "bin/pisces-h01").write_bytes(b"tamper")
            invoke(*verify, rc=2)
