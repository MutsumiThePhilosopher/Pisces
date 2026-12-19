"""No real sign-in, calls, credentials or QQ activity."""
import json
import subprocess
import tempfile
import unittest

from native import BASE
from pisces_h01 import budget, codex_rpc, native_model
from pisces_h01.codec import Rejected

ENTRY = BASE / "deploy/chatgpt-session"


class NativeModel(unittest.TestCase):
    def test_T11_T12_masked_header_is_inert_only_in_native_input(self):
        body="Earlier event abcdef01-<redacted:card>-abcdef123456"
        def request(content,role="user",system="instruction"):
            return dict(system=system,messages=[dict(role=role,content=content),
                                                 dict(role="user",content="follow-up")],max_output=256)
        self.assertEqual(codex_rpc.native_prompt(request(body)),request(body))
        for value in (request(body,role="assistant"),request("x",system=body),
                      request(body+" Bearer "+"x"*20),request(body+" api_key="+"w"*21),
                      request("prefix <redacted:card> <redacted:value>"),
                      request("<redacted:card-contents>"), request("password=<redacted:card>")):
            with self.assertRaisesRegex(Rejected,"sensitive"):
                codex_rpc.native_prompt(value)
        with self.assertRaises(Rejected):
            codex_rpc.native_reply({"response":body},256)

    def test_T12_closed_prompt_reply_and_compulsory_ledger(self):
        pin = native_model.SIMULATED
        prompt = dict(system="two\nlines", messages=[dict(role="user", content="Hello\n")], max_output=512)
        request = dict(model=pin, prompt=prompt, index=0)
        self.assertEqual(native_model.validate_request(request, pin, set()), 0)
        for obj in [dict(request, endpoint="local"), dict(request, model="gpt-default"),
                    dict(request, index=True), dict(request, index=6), dict(request, prompt={})]:
            with self.assertRaises(Rejected):
                native_model.validate_request(obj, pin, set())
        with self.assertRaises(Rejected):
            native_model.validate_request(request, pin, {0})
        for change in (dict(messages=[dict(role="system", content="replace")]),
                       dict(system="Bearer "+"z"*22), dict(messages=[]), dict(max_output=2049),
                       dict(messages=[dict(role="user", content="line", tool="x")]),
                       dict(messages=[dict(role="user", content="x"*100001)])):
            with self.assertRaises(Rejected):
                codex_rpc.native_prompt(dict(prompt, **change))
        data = dict(response="hello\nthere", usage=dict(in_tok=16, out_tok=8))
        self.assertEqual(native_model.decode(data, 10), data)
        measured=dict(data,observed=dict(effort="max",request_ms=9294))
        with self.assertRaises(Rejected):
            native_model.decode(measured,10)
        self.assertEqual(native_model.decode(measured,10,operator=True),measured)
        for value in [dict(request_ms=-1),dict(effort="custom"),dict(debug="unsafe"),
                      dict(effort="low"),dict(effort="medium"),dict(effort="xhigh")]:
            with self.assertRaises(Rejected):
                native_model.decode(dict(measured,observed=dict(measured["observed"],**value)),10,operator=True)
        for change in (dict(response=""), dict(response="Bearer "+"z"*22), dict(usage={}),
                       dict(response="X"*41), dict(usage=dict(in_tok=5, out_tok=11)),
                       dict(response=dict(role="assistant"))):
            with self.assertRaises(Rejected):
                native_model.decode(dict(data, **change), 10)

    def test_T09_T12_no_implicit_provider_or_budget_increase(self):
        with tempfile.TemporaryDirectory() as work:
            args = dict(native_trial=True, max_calls=6, max_seconds=270, max_output=2048, authorized=True)
            for change in (dict(authorized=False), dict(max_calls=7), dict(max_seconds=301),
                           dict(max_output=2049), dict(challenge=True), dict(weights="/tmp/other")):
                with self.assertRaises(Rejected):
                    budget.create(work, native_model.SIMULATED, **dict(args, **change))
            budget.create(work, native_model.SIMULATED, **args)
            self.assertEqual(budget.snapshot(work)["calls_limit"], 6)
        for command in (["--url", "https://invalid.invalid"], ["--model", "gpt-default"],
                        ["--offline", "--allow-synthetic-trial"]):
            self.assertEqual(subprocess.call([ENTRY, *command]), 2)

    def test_T08_T11_T12_offline_app_server_full_native_feedback_and_reply(self):
        p = subprocess.run([ENTRY, "--offline"], text=True, timeout=100, capture_output=True)
        self.assertEqual(p.returncode, 0, (p.stdout[-320:], p.stderr[-250:]))
        result = json.loads(p.stdout)
        self.assertTrue(result["ok"] and result["simulated"])
        self.assertEqual(result["provider_turns"], 0)
        self.assertEqual(result["calls_limit"], 6)
        r = result["result"]
        self.assertTrue(r["usage_simulated"] and r["synthetic"] and r["ledger_matches"])
        self.assertEqual(r["model"], native_model.SIMULATED)
        self.assertTrue(r["stopped"] and r["paused"] and r["replay_matches"])
        self.assertTrue(r["drained"])
        self.assertEqual(r["local_replies"], 1)
        self.assertFalse(r["sent_external"])
        self.assertGreaterEqual(r["calls"], 3)
        self.assertLessEqual(r["calls"], result["calls_limit"])
        self.assertEqual(r["subsequent"]["status"], "verified")
        self.assertTrue(any(x["messages"] >= 3 for x in r["provider_inputs"]))
        self.assertTrue(len(r["shell_exits"]) >= 2 and not any(r["shell_exits"]))
        for text in ("sim-reader", "Local receipt.", "Choose ONE function for this wakeup", "/private",
                     "code_verifier", "Authorization"):
            self.assertNotIn(text, p.stdout + p.stderr)

    def test_T09_T11_delayed_concurrent_reply_drains_to_ledger(self):
        p = subprocess.run([ENTRY, "--offline-overlap"], text=True, timeout=115, capture_output=True)
        self.assertEqual(p.returncode, 0, (p.stdout[:450], p.stderr[-250:]))
        data = json.loads(p.stdout)
        r = data["result"]
        self.assertTrue(data["overlap"] and data["simulated"] and r["drained"] and r["ledger_matches"])
        self.assertEqual(data["provider_turns"], 0)
        self.assertEqual(r["local_replies"], 1)
        self.assertTrue(r["stopped"] and r["paused"] and not r["sent_external"])
        self.assertTrue(4 <= r["calls"] == len(data["requests"]) <= 6)
        hints = [q["hint"] for q in data["requests"]]
        self.assertEqual(hints.count("responder"), 1)
        self.assertEqual(hints.count("notes"), 1)
        self.assertGreaterEqual(hints.count("monolith"), 2)
        self.assertTrue(all(q["rtt_s"] >= 3 for q in data["requests"]))
        self.assertEqual(r["subsequent"]["status"], "verified")

    def test_T12_closed_failure_telemetry(self):
        good = dict(phase="accounting", category="ledger", **dict.fromkeys(native_model.COUNTS, 0))
        self.assertEqual(native_model.failure_report(good), good)
        for change in [dict(phase="invalid"), dict(category="untrusted content"),
                       dict(errors=True), dict(reserved="sample"), dict(text="untrusted content")]:
            with self.assertRaises(Rejected):
                native_model.failure_report(dict(good, **change))
        p = subprocess.run([BASE / "deploy/sealed-lab", "model-pipe"], text=True,
                           input='{"model":"untrusted content","calls":6,"seconds":270}\n',
                           capture_output=True, timeout=35)
        self.assertEqual(p.returncode, 0)
        self.assertNotIn("untrusted content", p.stdout+p.stderr)
        state = native_model.failure_report(json.loads(p.stdout)["failure"])
        self.assertEqual(state["phase"], "bootstrap")
        self.assertEqual((state["deliveries"], state["ledger"], state["reserved"]), (0, 0, -1))
