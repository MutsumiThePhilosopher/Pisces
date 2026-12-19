"""Operator-only redacted readout at the actual CLI, from a closed native synthetic run."""
import json
import os
import subprocess
import secrets
import tempfile
import unittest
from pathlib import Path

from native import BASE
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.journal import uuid4
from sandbox import sealed
from test_dual_vault import run
from test_period_mail import private_log


class Inspect(unittest.TestCase):
    def test_M01_M05_M11_M12_C17_closed_readouts_have_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()/"view"
            title="The lighthouse "+"".join(secrets.choice("abcdefghijklmnop") for _ in range(13))
            launch=subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                env=sealed.BASE_ENV,input=title.encode(),capture_output=True,timeout=125)
            self.assertEqual(launch.returncode,0,launch.stderr[-256:])
            def command(op,*ids):
                return [BASE/"deploy/pisces-continuity","--"+op,slot,*ids]
            def cli(op,*ids):
                return run(command(op,*ids),None,sealed.BASE_ENV)
            trial=cli("offline-long")
            period,=slot.glob("v2-*")
            history=private_log(slot,2)
            original=cli("preflight")
            def fingerprint():
                return [(str(p.relative_to(slot)),p.lstat().st_mtime_ns,p.lstat().st_size)
                         for p in sorted(slot.rglob("*"))]
            frozen=fingerprint()
            evidence={}
            def inspect(name,*ids):
                report=cli(name,*ids)
                self.assertTrue(report["ok"])
                self.assertFalse(report["new_calls"] or report["new_effects"] or report["automatic_resume"])
                self.assertFalse(report["live_owner"])
                if report["scope"]=="last_verified_checkpoint":
                    self.assertEqual(report["generation"],2)
                    self.assertFalse(report["active_included"])
                for val in (title,"Compare the endings","volatile-protocol-test","workdir/",
                            str(slot),"chat.postMessage","receipt-001","I compared the two editions.",
                            "reasoning_content","tool_call_id","U01TESTABC"):
                    self.assertNotIn(val,canonical(report))
                evidence[name]=report
                return report["data"]
            caps=inspect("capabilities")["providers"]
            self.assertEqual(inspect("providers")["providers"],caps)
            self.assertEqual(caps["deepseek"]["evidence"],"synthetic")
            self.assertTrue(caps["deepseek"]["stream_observed"])
            self.assertTrue(caps["deepseek"]["tool_feedback_observed"])
            self.assertFalse(caps["codex"]["steering_enabled"])
            self.assertEqual(caps["codex"]["reference_scope"],"schema_only")
            self.assertIn("semantic_steer",caps["codex"]["unverified"])
            self.assertEqual(caps["deepseek"]["reference_scope"],"documented")
            budget=inspect("budget")
            self.assertEqual(budget["shared_reserved"],trial["simulated"])
            self.assertEqual(budget["providers"]["codex"]["prior_tokens"],12000)
            self.assertEqual(budget["providers"]["deepseek"]["prior_micro"],500)
            self.assertFalse(budget["providers"]["deepseek"]["unknown_price"])
            self.assertIsNone(budget["providers"]["codex"]["provider_charge"])
            current=cli("status")
            self.assertIsNone(current["active_provider"])
            self.assertIsNone(current["focus_thread"])
            self.assertIsNone(current["pending_request"])
            calls=inspect("units")
            self.assertEqual(calls["total"],trial["simulated"])
            request=next(x["request"] for x in reversed(calls["items"]) if x["provider"]=="deepseek")
            unit=inspect("inspect-unit",request)
            self.assertEqual(unit["request"],request)
            self.assertEqual(unit["provider"],"deepseek")
            self.assertEqual(unit["receive"],15000)
            self.assertEqual(unit["service"]["state"],"closed")
            self.assertEqual(unit["service"]["role"],"monolith")
            self.assertFalse(unit["service"]["errors"])
            self.assertGreaterEqual(unit["service"]["units"],4)
            self.assertGreater(unit["manifest"]["included"]["paired_feedback"],0)
            self.assertEqual(unit["manifest"]["included"]["workset"],1)
            self.assertTrue(unit["presented"] and unit["end"])
            self.assertGreater(unit["manifest"]["bytes"],0)
            packet=inspect("inspect-context",request)
            self.assertEqual(packet["manifest"],unit["manifest"])
            jobs=inspect("jobs")
            self.assertTrue(jobs["items"])
            action=jobs["items"][-1]
            self.assertEqual(inspect("jobs",action["id"])["items"],[action])
            self.assertEqual(inspect("replay")["digest"],original["continuity_digest"])
            self.assertEqual(inspect("explain-focus",request)["winner"],unit["thread"])
            provider=inspect("explain-provider",request)
            self.assertEqual(provider["provider"],"deepseek")
            self.assertEqual(provider["binding_reason"],"existing_binding")
            self.assertEqual(provider["prior_same_session"],3)
            first=next(x["request"] for x in calls["items"] if x["provider"]=="deepseek")
            why=cli("explain-provider",first)["data"]
            self.assertEqual(why["binding_reason"],"paired_exploration")
            self.assertEqual(why["prior_same_session"],0)
            self.assertIn("lease",why["queue"]["bounds"])
            self.assertGreaterEqual(why["queue"]["candidates"][0]["weight"],1)
            self.assertEqual(inspect("migration-report")["events"],[])
            session=inspect("inspect-session",unit["session"])
            self.assertFalse(session["live_resume_verified"])
            self.assertEqual(session["protocol_retention"],"volatile")
            self.assertEqual(session["units"],4)
            threads=inspect("threads")
            self.assertTrue(any(x["id"]==unit["thread"] for x in threads["items"]))
            thread=inspect("inspect-thread",unit["thread"])
            self.assertTrue(any(x["id"]==unit["session"] for x in thread["sessions"]))
            self.assertGreaterEqual(thread["revision"],unit["revision"])
            for args in (("inspect-unit","../../invalid"),("threads",uuid4()),
                         ("inspect-thread",uuid4()),("drain",uuid4())):
                rejected=subprocess.run(command(*args),capture_output=True,env=sealed.BASE_ENV,timeout=40)
                self.assertNotEqual(rejected.returncode,0)
                self.assertNotIn(b"invalid",rejected.stderr)
            self.assertEqual(fingerprint(),frozen)
            self.assertEqual(cli("preflight"),original)
            self.assertEqual(history,private_log(slot,2))
            self.assertFalse((period/"stage").exists() or (period/"drain").exists())
            if os.environ.get("H01_EVIDENCE"):
                dest=Path(os.environ["H01_EVIDENCE"])/"inspection.json"
                dest.write_text(json.dumps(dict(network=False,source="synthetic",preserved=hashed(history.hex()),
                    data=evidence),sort_keys=True,indent=2)+"\n")
