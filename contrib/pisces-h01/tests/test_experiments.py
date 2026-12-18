from collections import defaultdict
from pathlib import Path
import tempfile
import unittest

from support import Case
from experiments.design import GROUPS, SEEDS, SCENARIOS, generate, plan
from experiments.runner import options, run
from experiments.gguf import options as gguf_options
from experiments.scenarios import response, _precision
from pisces_h01.codec import Rejected, canonical, hashed, public_data
from pisces_h01.config import write_private
from sandbox.execute import _local_message
from sandbox.profile import preflight
from pisces_h01 import budget


class Design(unittest.TestCase):
    def test_native_provider_flags_accepted_without_altering_sampling(self):
        fixed = ["--model", "offline-model", "--max-tokens", "832"]
        for args in ([], ["--thinking"], ["--thinking", "low", "--no-stream"],
                     ["--effort", "high", "--thinking", "--system-prompt-file", "/tmp/system"]):
            settings = gguf_options(fixed + args)
            self.assertEqual(settings.max_tokens, 832)
            self.assertEqual(settings.model, "offline-model")

    def test_matched_conditions_generalization_and_holdouts(self):
        blocks = defaultdict(set)
        worlds = defaultdict(set)
        for t in plan():
            case, seed, h = t["case"], t["seed"], t["history"]
            body = generate(case, seed, h)
            public_data(body)
            worlds[case].add(hashed(body))
            blocks[case, seed, h].add(t["arm"])
            if case == "B05":
                paired = generate(case, seed, 1-h)
                self.assertEqual(body["question"], paired["question"])
                self.assertNotEqual(body["truth"], paired["truth"])
                self.assertNotEqual(body["lessons"], paired["lessons"])
            if case == "B01":
                self.assertNotEqual(*body["files"])
                changes = set(a != b for a, b in zip(body["series"], body["series"][1:]))
                self.assertEqual(changes, {True, False})
        self.assertTrue(all(arms == set("ABCDE") for arms in blocks.values()))
        self.assertTrue(all(len(worlds[c]) >= 5 for c in SCENARIOS))
        self.assertEqual(len(blocks), len(SEEDS)*7)
        for arm, switch in (("C", "revision"), ("D", "error_candidates"), ("E", "background")):
            self.assertEqual(GROUPS[arm], dict(GROUPS["B"], **{switch: False}))

    def test_no_live_inference_without_intent_and_all_budgets(self):
        self.assertFalse(options([]).live_local)
        flag = ["--live-local", "--weights", "none", "--venv", "none",
                "--weights-sha256", "0"*64]
        for args in (flag, [*flag, "--authorize-local-inference"], ["--smoke", "--weights", "x"],
                     ["--seeds", "11", "11"]):
            with self.assertRaises(Rejected):
                options(args)
        with self.assertRaisesRegex(Rejected, "insufficient_batch_calls"):
            run(["--smoke", "--total-calls", "1"])

    def test_seal_submission_no_rescore_no_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "decision.json"
            self.assertEqual(response(root, 0), (None, "missing"))
            valid = {"round": 0, "answer": "one", "p": .25}
            f.write_text(canonical(valid))
            first = response(root, 0)
            self.assertEqual(response(root, 1), (None, "invalid"))
            for changes in (dict(p=True), dict(confidence=2), dict(refs=["other"]), dict(code="a")):
                f.write_text(canonical(dict(valid, **changes)))
                self.assertEqual(response(root, 0), (None, "invalid"))
            f.rename(root / "hidden")
            f.symlink_to(root / "hidden")
            self.assertEqual(response(root, 0), (None, "invalid"))
            self.assertEqual(first, (valid, "submitted"))
            self.assertEqual(_precision(None, ["x"]), None)

    def test_T12_live_preflight_and_nested_termination_gate_before_weights(self):
        state = preflight()
        proc = Path("/proc/thread-self/children").is_file()
        self.assertEqual(state["kernel_children"], proc)
        # Even on a compatible kernel these requests cannot reach inference.
        # No model, interpreter or result destination is supplied.
        with tempfile.TemporaryDirectory() as work:
            absent = str(Path(work) / "missing.gguf")
            failure = "new_output_path" if state["live_ready"] else "live_isolation_unavailable"
            with self.assertRaisesRegex(Rejected, failure):
                run(["--live-local", "--weights", absent, "--venv", work, "--weights-sha256",
                     "0"*64, "--authorize-local-inference", "--max-calls", "1",
                     "--max-output", "64", "--seconds", "60", "--total-seconds", "600",
                     "--total-calls", "10", "--cases", "B05", "--seeds", "13"])
            with self.assertRaises(FileNotFoundError if proc else Rejected) as denial:
                budget.create(work, "gguf-negative-test", max_calls=1, max_seconds=60,
                              max_output=64, weights=absent, interpreter=absent, authorized=True)
            if not proc:
                self.assertEqual(str(denial.exception), "termination_required")
            self.assertFalse((Path(work)/budget.FILENAME).exists())


class SimulatedACL(Case):
    settings = dict(identity_scope="informed_test")

    def test_T12_synthetic_peers_only_refusal_omits_body(self):
        n = self.native
        def submit(target, sender=None):
            data = {"type": "message", "source": "chat", "from": sender or n.name,
                    "to": target, "content": "synthetic note"}
            return _local_message(data, self.control, n.root, n.repo)
        with self.assertRaises(Rejected):
            submit("sim-a")
        write_private(self.control.directory / "synthetic-peers.json",
                      canonical({"sim-a": True, "sim-b": False}).encode())
        with self.assertRaises(Rejected):
            submit("sim-a", "other")
        with self.assertRaises(Rejected):
            submit("outside")
        with self.assertRaisesRegex(Rejected, "contact_refused"):
            submit("sim-b")
        self.assertNotIn("synthetic note", canonical(n.rows("policy-refusal")))
        receipt = submit("sim-a")
        message, = n.rows("message")
        self.assertEqual(message["step_id"], receipt)
        self.assertTrue(message["simulated"])
        self.assertEqual(message["to"], "sim-a")
        self.assertFalse(n.rows("delivery"))
