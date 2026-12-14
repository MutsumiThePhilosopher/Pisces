from archive_fixture import needs_fixture
from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np

from acoustic_pair import Paired
from acoustic_signature import Scanner, SignatureMemory
from overlap_scene import A, B, RATE, assignment, learn, practice, score, tone, wire
from overlap_summary import totals
from recurrent_audio import Recognizer


class PairTests(unittest.TestCase):
    def setUp(self):
        self.bank = SignatureMemory()

    def test_known_only_after_repetition(self):
        signal = tone(A[0])
        for n in range(1, 4):
            self.bank.hear(np.pad(signal, 5000), learn=True)
            self.assertEqual(bool(Paired(self.bank).columns), n == 3)
        x = wire(np.pad(.6*signal, RATE))
        self.assertEqual(len(Paired(self.bank).feed(x, final=True)), 1)

    def test_streaming_and_immutable_evaluation(self):
        raw, truth = practice(A, np.random.default_rng(51))
        labels, _ = assignment(learn(self.bank, raw), truth)
        self.assertTrue(set(A).issubset(labels.values()))
        data = wire(np.concatenate([np.pad(.5*tone(k), RATE) for k in A]))
        before = deepcopy(self.bank)
        for method in (Paired, Recognizer, Scanner):
            full = method(self.bank).feed(data, final=True)
            self.assertTrue(full)
            reader = method(self.bank)
            chunked = []
            for i in range(0, len(data), 317):
                chunked.extend(reader.feed(data[i:i+317], final=i+317>=len(data)))
            self.assertEqual(chunked, full)
        self.assertEqual(self.bank.counts, before.counts)
        for saved, current in zip(before.taps, self.bank.taps, strict=True):
            np.testing.assert_array_equal(saved, current)

    def test_retention_and_capacity(self):
        rng = np.random.default_rng(7721)
        learn(self.bank, practice(A, rng)[0])
        old = list(self.bank.recurring_signatures())
        learn(self.bank, practice(B, rng)[0])
        self.assertGreater(len(Paired(self.bank).columns), len(old))
        for key, code in old:
            np.testing.assert_array_equal(dict(self.bank.recurring_signatures())[key], code)
        self.assertEqual(Paired(self.bank).feed(bytes(4*RATE), final=True), [])
        with self.assertRaises(ValueError):
            Paired(self.bank).feed(b"x", final=True)

    def test_denominator_and_duplicate_penalty(self):
        rows = [(120, 1), (310, 1), (3400, 1), (5200, 1)]
        truth = [(0, "ring", .9, None), (3000, "other", .5, None)]
        stats = score(rows, truth, {1: "ring"}, {"ring"}, 1)
        self.assertEqual(stats["counts"], {"multiple": 1, "false": 1})
        self.assertEqual(len(stats["extras"]), 1)

    @needs_fixture("overlap-holdout.json", "overlap-summary.json")
    def test_fixed_split(self):
        folder = Path(__file__).parent/"evidence"
        report = totals(folder/"overlap-holdout.json", "holdout")
        self.assertEqual(json.loads(json.dumps(report)), json.loads((folder/"overlap-summary.json").read_bytes()))
        group = report["results"]["paired"]["groups"]
        self.assertGreater(group["after"]["correct"], report["results"]["stream"]["groups"]["after"]["correct"])
        self.assertEqual(group["after"]["familiar"], 216)
        self.assertEqual(group["speech"]["extra_detections"], 45)
