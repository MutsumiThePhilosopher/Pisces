"""Sealed deployment, not just stand-alone bwrap. Uses the real dispatcher."""
import json
import subprocess
import unittest

from native import BASE


class Sealed(unittest.TestCase):
    def invoke(self, mode, rc=0):
        proc = subprocess.run([BASE / "deploy/sealed-lab", mode], env=dict(PATH="/usr/bin:/bin",
                              LANG="C.UTF-8"), text=True, timeout=100, capture_output=True)
        self.assertEqual(proc.returncode, rc, proc.stderr[-250:])
        self.assertNotIn("/private", proc.stdout)
        if not rc:
            result = json.loads(proc.stdout)
            self.assertTrue(result["ok"] and result["stopped"] and result["replay"])
            self.assertEqual(result["mode"], mode)
            self.assertEqual(result["provider"], "offline-h01")
            self.assertTrue(all(x["exit"] == 0 for x in result["executions"]))
            return result

    def test_T12_disposable_sandboxes_and_no_custom_command(self):
        self.invoke("shell", rc=3)
        info = self.invoke("confined")
        self.assertEqual((info["monolith_requests"], info["slots_used"]), (1, 1))
        self.assertGreaterEqual(info["calls"], 1)

    def test_T08_T11_two_fresh_sandboxes_for_one_run_and_ablation(self):
        checked, control = self.invoke("feedback"), self.invoke("feedback-control")
        self.assertEqual((checked["slots_used"], control["slots_used"]), (2, 1))
        self.assertEqual((checked["monolith_requests"], control["monolith_requests"]), (2, 1))
        self.assertEqual(checked["types"]["shellm-run"], 1)
        self.assertTrue(checked["next_observation"] and checked["next_prediction"])
        self.assertIsNone(control["next_observation"])
        for arm in (checked, control):
            self.assertEqual(arm["types"]["shellm-run"], 1)
            self.assertIn(arm["timings"]["timer"], ("monolith.wake_at", "claimed/monolith",
                                                    "sent/monolith", "dispatched"))
            self.assertTrue(arm["monolith_requests"] <= arm["calls"] <= 12)
            self.assertEqual(arm["extra_timer_requests"], 0)
            self.assertNotIn("message", arm["types"])
            self.assertNotIn("delivery", arm["types"])
