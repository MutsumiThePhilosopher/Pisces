"""Independent scoring, state-only file boundary and observation controls."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


enabled = all(importlib.util.find_spec(n) for n in ("torch","numpy","safetensors"))
if enabled:
    from safetensors.torch import save_file
    import torch
    from .bridge import Bridge,Layout
    from .closed import DAYS,permutation,read_only_state,score,write_inputs
    from .change import measure
    from .curriculum import paired


@unittest.skipUnless(enabled,"torch + NumPy + safetensors required")
class Closed(unittest.TestCase):
    def trial(self):
        order = permutation(16)
        ledger = dict(sha256="XYZ",split="dev",versions=dict(adapter="A"),shape=[16,4,8],
                      program="P",bytes_per_history=128,size=2100,all_disabled_writes_equal_zero=True,
                      resources={},seconds=0.)
        decisions = {}
        for latest in (0,1):
            options = DAYS if latest else DAYS[::-1]
            def emit(x):
                chosen = options.index(DAYS[x])
                return dict(raw=40+x,binary=x,choice=chosen,forecast=[float(1-chosen),float(chosen)])
            known = [(j%2 if latest else j//2%2) for j in order]
            decisions[str(latest)] = dict(options=options,runs=dict(
                ordinary=[emit(x) for x in known],swap=[emit(1-x) for x in known],
                cut_read=[emit(0)]*16,clear=[emit(0)]*16))
        answers = dict(split="dev",memory="XYZ",versions=dict(adapter="A"),program="P",
                       outputs=decisions,language_tokens=[40,41],seconds=0.,resources={})
        return ledger,answers

    def test_independent_grader(self):
        for r in score(*self.trial())["categories"].values():
            self.assertEqual(r["swap_transferred"],16)
            self.assertEqual(r["swap_changed_all_three_and_transferred"],16)
            self.assertEqual(r["scores"]["ordinary"]["paired"]["joint"],8)
            self.assertEqual(r["scores"]["ordinary"]["brier"],0.)
            self.assertEqual(r["scores"]["swap"]["individual"]["joint"],0)
            self.assertEqual(r["scores"]["clear"]["paired"]["joint"],0)

    def test_both_questions_require_distinct_responses_after_change(self):
        _,out = self.trial()
        for key in ("confirmed","changed"):
            self.assertEqual(measure(out,"ordinary")[key]["correct_for_both_questions"]["joint"],8)
        for group in out["outputs"].values():
            for row in group["runs"]["ordinary"]:
                row["raw"] = 40
        self.assertEqual(measure(out,"ordinary")["changed"]["correct_for_both_questions"]["joint"],0)

    def test_joint_curriculum(self):
        for left,right in paired(999,8):
            self.assertEqual([e.notice for e in left],[e.notice for e in right])
            self.assertEqual({(a.truth,b.truth) for a,b in zip(left,right)}, {(0,0),(1,0),(0,1),(1,1)})

    def test_invariant_wrong_answers_receive_no_transfer_credit(self):
        ledger,responses = self.trial()
        for group in responses["outputs"].values():
            for n in ("ordinary","swap"):
                group["runs"][n] = group["runs"]["clear"]
        for r in score(ledger,responses)["categories"].values():
            self.assertEqual(r["swap_transferred"],16)
            self.assertEqual(r["swap_changed_all_three_and_transferred"],0)

    def test_capture_of_extra_answer_fails(self):
        a,b = self.trial()
        b["outputs"]["1"]["runs"]["clear"][3] = dict(raw=41,binary=1,choice=1,forecast=[0.,1.])
        with self.assertRaises(RuntimeError):
            score(a,b)
        a["sha256"] = "changed"
        with self.assertRaises(ValueError):
            score(a,b)

    def test_state_contains_no_extra_keys_or_metadata(self):
        bridge = Bridge(Layout(16,width=16))
        with tempfile.TemporaryDirectory() as folder:
            f = str(Path(folder)/"test.safetensors")
            data = {"state":bridge.initial(4)}
            save_file(data,f)
            torch.testing.assert_close(read_only_state(f,bridge),data["state"])
            save_file(data,f,metadata=dict(old="something"))
            with self.assertRaises(ValueError):
                read_only_state(f,bridge)
            save_file(dict(data,answer=torch.ones(4)),f)
            with self.assertRaises(ValueError):
                read_only_state(f,bridge)

    def test_no_fit_in_held_out_and_equal_prefix(self):
        dev = {doc for b in write_inputs("dev") for doc in b}
        final = {doc for b in write_inputs("test") for doc in b}
        self.assertEqual((len(dev),len(final)),(16,32))
        self.assertFalse(dev&final)
