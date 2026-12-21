"""Run a real one-use worker through the sealed controller and both feedback checks."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deep_fixture import call, chat
from test_dual_vault import old_checkout
from test_period_mail import private_log
from test_period_vault import changes

from pisces_h01.continuity.actions import verified_timeout
from sandbox import managed_period as owner
from sandbox import period_flash, sealed


class SealedDeadline(unittest.TestCase):
    def test_feedback_after_namespace_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            slot = root / "slot"
            legacy = old_checkout(root) / "deploy/pisces-night"
            initial = subprocess.run(
                [legacy, "--offline", slot, "--once"],
                input=b"Check both buoys.",
                env=sealed.BASE_ENV,
                capture_output=True,
                timeout=165,
            )
            self.assertEqual(initial.returncode, 0, initial.stderr[-180:])
            prefix = private_log(slot, 1)
            original = period_flash.Service.__init__
            first = call(
                "sandbox_job",
                "printf early > abandoned.txt\n"
                "printf discarded-output\nsleep 30\nprintf late > late.txt",
            )
            dependent = call("sandbox_job", "printf wrong > skipped.txt")
            second = call("sandbox_job", "printf once >> replacement.txt; FINAL='Another approach.'")
            seen = []

            def answer(raw):
                tools = [m for m in json.loads(raw)["messages"] if m["role"] == "tool"]
                seen.append(tools)
                if len(seen) == 1:
                    return chat(tools=[first, dependent])
                self.assertEqual(len(seen), 2)
                receipt, skipped = tools
                self.assertEqual(skipped["tool_call_id"], dependent["id"])
                self.assertEqual(
                    json.loads(skipped["content"]), dict(executed=False, reason="prior_tool_timeout")
                )
                self.assertEqual(receipt["tool_call_id"], first["id"])
                timeout = json.loads(receipt["content"])
                self.assertEqual(timeout["rc"], 124)
                self.assertIn("tool_timeout", timeout["stderr"])
                self.assertNotIn("discarded-output", receipt["content"])
                self.assertFalse(timeout["stdout"] or timeout["final"])
                return chat(tools=[second])

            def install(service, authority):
                original(service, authority)
                self.assertFalse(service.external)
                service.fixture.respond = answer

            with patch.object(period_flash.Service, "__init__", install):
                owner.entry("offline-budget", str(slot))
            (path,) = slot.glob("v2-*")
            _, frame = owner.receipts(path)
            stamp = owner.read(path / "sealed")
            self.assertTrue(stamp["ok"], (stamp["reason"], stamp["failures"], len(seen)))
            self.assertTrue(stamp["stopped"] and stamp["replay_matches"])
            self.assertFalse(stamp["external"] or stamp["automatic_resume"] or stamp["failures"])
            self.assertFalse(any(stamp["pending"].values()) or frame["mail"]["unknown"])
            self.assertEqual([len(row) for row in seen], [0, 2])
            self.assertEqual(frame["report"]["providers"]["deepseek"]["units"], 2)
            self.assertFalse((path / "stage").exists())
            self.assertEqual(private_log(slot, 1), prefix)
            self.assertTrue(private_log(slot, 2).startswith(prefix))
            rows = [r["data"] for r in changes(slot, 2, "action")]
            (timeout,) = [a for a in rows if a.get("timeout")]
            self.assertEqual(timeout["call"], first["id"])
            self.assertTrue(verified_timeout(timeout, json.loads(seen[1][0]["content"])))
            (ok,) = [a for a in rows if a.get("call") == second["id"] and a["state"] == "finished"]
            self.assertEqual([e["operation"] for e in ok["effects"]], ["publish"])
            image = slot / "checkpoints/v2"
            (replacement,) = image.rglob("replacement.txt")
            self.assertEqual(replacement.read_text(), "once")
            self.assertFalse(any(a.get("call") == dependent["id"] for a in rows))
            self.assertFalse(
                any(list(slot.rglob(name)) for name in ("abandoned.txt", "late.txt", "skipped.txt"))
            )
            attempts = [
                a
                for a in rows
                if a.get("started") and a["state"] == "running" and a["call"] == first["id"]
            ]
            self.assertEqual(len(attempts), 1)
            review = owner.entry("preflight", str(slot))
            self.assertTrue(review["ready"])
            self.assertEqual(stamp["digest"], review["continuity_digest"])
            self.assertFalse(review["new_calls"] or review["new_effects"])
            if os.environ.get("H01_EVIDENCE"):
                out = dict(
                    offline=True,
                    model_calls=2,
                    external=False,
                    attempts=timeout["attempts"],
                    worker_rc=timeout["rc"],
                    reported_rc=124,
                    reason=timeout["reason"],
                    pending=stamp["pending"],
                    replay_matches=True,
                    stopped=stamp["stopped"],
                    published_after_timeout=False,
                    replacement_count=1,
                    skipped=1,
                )
                (Path(os.environ["H01_EVIDENCE"]) / "period-deadline.json").write_text(
                    json.dumps(out, sort_keys=True, indent=2) + "\n"
                )
