"""The offline test suite never opens a real provider session."""
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from native import BASE
from pisces_h01 import budget, codex_rpc, diagnostic
from pisces_h01.codec import Rejected


def client(*events):
    stream = io.BytesIO(b"".join((json.dumps(x)+"\n").encode() for x in events))
    return codex_rpc.Client(SimpleNamespace(stdout=stream, stdin=io.BytesIO()))


class Diagnostic(unittest.TestCase):
    def test_private_wake_contract_is_bounded_and_does_not_set_tool_permissions(self):
        self.assertEqual(codex_rpc.wake_instructions(0),"")
        for remaining in (1,2,3):
            wake=codex_rpc.wake_instructions(remaining)
            self.assertIn("Available Bash turns including this one: "+str(remaining),wake)
            self.assertEqual("No further feedback" in wake,remaining==1)
            self.assertIn("No messaging or direct network access",wake)
            self.assertIn("FINAL in a successful block",wake)
            self.assertNotIn("self-directed inquiry",wake)
            self.assertNotIn("last block",wake)
            self.assertNotIn("shares this upper bound",wake)
        for value in (-1, True, "2", 4, 1.5):
            with self.assertRaises(Rejected):
                codex_rpc.wake_instructions(value)
        with self.assertRaisesRegex(Rejected,"private_wake"):
            codex_rpc.provider(None, {}, None, wake_turns=2)

    def test_operator_shared_window_is_distinct_even_for_the_last_three_blocks(self):
        for value in (1, 3, 4, 180):
            self.assertIn("shares this upper bound",codex_rpc.wake_instructions(value,shared=True))
        for value in (0, -1, 181, "180", True, 3.8):
            with self.assertRaises(Rejected):
                codex_rpc.wake_instructions(value,shared=True)
        with self.assertRaisesRegex(Rejected,"private_wake"):
            codex_rpc.provider(None, {}, None, wake_turns=4,shared=True)
        with self.assertRaisesRegex(Rejected,"private_wake"):
            codex_rpc.wake_instructions(2,shared="True")

    def test_explicit_model_requires_a_visible_offer_and_exact_response(self):
        desired = "gpt-1.0-terra"
        def fake(visible=True, response=desired, levels=("low","medium","high","xhigh","max")):
            entries = [dict(model=desired, hidden=not visible, isDefault=False,
                            supportedReasoningEfforts=[{"reasoningEffort": k} for k in levels]),
                       dict(model="gpt-default", hidden=False, isDefault=True,
                            supportedReasoningEfforts=[{"reasoningEffort":k} for k in ("high","max")])]
            return client(dict(id=1, result={}), dict(id=2, result=dict(data=entries)),
                          dict(id=3, result=dict(modelProvider="openai", model=response,
                               approvalPolicy="never", thread=dict(id="demo", ephemeral=True),
                               sandbox=dict(type="readOnly", networkAccess=False))))
        rpc = fake()
        self.assertEqual(rpc.prepare("/tmp", desired), desired)
        self.assertEqual(rpc.terra, [desired])
        self.assertEqual(rpc.started, 0)
        self.assertEqual(rpc.effort,"high")
        self.assertEqual(rpc.available_efforts,["high","max"])
        reflective = fake(levels=("max","low","xhigh","high","medium"))
        reflective.prepare("/tmp", desired, reflective=True)
        self.assertEqual(reflective.effort,"max")
        for mode,levels in ((True,("high","medium","low","xhigh")),(False,("low","medium","max"))):
            unsupported=fake(levels=levels)
            with self.assertRaisesRegex(codex_rpc.ProtocolError, "no_eligible_model"):
                unsupported.prepare("/tmp",desired,reflective=mode)
            self.assertNotIn(b"thread/start",unsupported.p.stdin.getvalue())
            self.assertEqual(unsupported.started,0)
        with self.assertRaisesRegex(codex_rpc.ProtocolError, "no_eligible_model"):
            fake(False).prepare("/tmp", desired)
        with self.assertRaisesRegex(Rejected, "policy"):
            fake(response="gpt-default").prepare("/tmp", desired)

    def test_T12_closed_grammar_and_one_turn_gate(self):
        obj = "sample" + "0a"*10
        result = dict(object=obj, actual="yes", status="contradicted")
        self.assertIn(obj, diagnostic.literal(result))
        for change in (dict(object=obj+"; :"), dict(object="file"), dict(actual="yes'"),
                       dict(status="$(ls)"), dict(extra="shell"), dict(object=obj+"\n")):
            with self.assertRaises(Rejected):
                diagnostic.literal(dict(result, **change))
        with tempfile.TemporaryDirectory() as d:
            cap = dict(max_calls=1, max_seconds=120, max_output=192, challenge=True, authorized=True)
            for change in (dict(authorized=False), dict(max_calls=2), dict(max_seconds=300),
                           dict(max_output=512)):
                with self.assertRaises(Rejected):
                    budget.create(d, "h01-diagnostic", **dict(cap, **change))
            budget.create(d, "h01-diagnostic", **cap)
            budget.reserve(d, "h01-diagnostic", 4096, 48, "")
            with self.assertRaisesRegex(Rejected, "budget_exhausted"):
                budget.reserve(d, "h01-diagnostic", 4096, 48, "")

    def test_T12_protocol_one_reply_no_tool_or_echo(self):
        result = dict(object="sample"+"3e"*10, actual="yes", status="contradicted")
        start = dict(id=4, result=dict(turn=dict(id="t")))
        common = dict(threadId="a", turnId="t")
        message = dict(method="item/completed", params=dict(
            **common, item=dict(type="agentMessage", text=json.dumps(result))))
        usage = dict(method="thread/tokenUsage/updated", params=dict(
            **common, tokenUsage=dict(total=dict(inputTokens=11, outputTokens=7, reasoningOutputTokens=2))))
        done = dict(method="turn/completed", params=dict(**common, turn=dict(id="t", status="completed")))
        rpc = client(start, usage, message, done)
        rpc.thread = "a"
        self.assertEqual(rpc.run("test"), dict(result=result, usage=dict(in_tok=11, out_tok=7, think_tok=2)))
        with self.assertRaisesRegex(Rejected, "one_turn"):
            rpc.run("test")
        self.assertEqual(rpc.p.stdin.getvalue().count(b"turn/start"), 1)
        for notice in (dict(method="item/started", params=dict(**common, item=dict(type="commandExecution"))),
                       dict(method="requestApproval", id=10), dict(method="model/rerouted"),
                       dict(method="error", params=dict(**common, error="429 private argument"))):
            rpc = client(start, notice, message, done)
            rpc.thread = "a"
            with self.assertRaises(codex_rpc.ProtocolError) as e:
                rpc.run("test")
            self.assertNotIn("private", str(e.exception))

    def test_T08_T12_native_challenge_simulated_response_and_no_credentials(self):
        exe = BASE / "deploy/chatgpt-probe"
        p = subprocess.run([exe, "--offline"], capture_output=True, timeout=60, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-300:])
        r = json.loads(p.stdout)
        for key in ("ok", "simulated", "synthetic", "context_receipt", "final_matches", "replay_matches"):
            self.assertTrue(r[key])
        self.assertEqual(r["turns"], 0)
        self.assertEqual(r["budget_reservations"], 1)
        self.assertEqual(r["shell_exits"], [0])
        self.assertFalse(r["sent_chat"] or r["dispatcher_started"] or r["via_proxy"])
        self.assertNotIn("sample", p.stdout)
        self.assertEqual(subprocess.run([exe, "--url", "https://invalid.invalid/"]).returncode, 2)
