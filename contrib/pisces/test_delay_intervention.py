"""Check matched inputs, retained errors and the frozen pilot."""

from archive_fixture import needs_fixture
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from delay_intervention import corpora
from sequence_replay import ordered_rule, measures


class DelayTests(unittest.TestCase):
    def test_training(self):
        train, labels, tests = corpora()
        for mode in ("prefix","suffix","mixed"):
            x = train[mode]
            np.testing.assert_array_equal(np.sort(x),np.sort(train["prefix"]))
            for i,row in enumerate(x):
                self.assertEqual(ordered_rule("F02" if i<len(x)//2 else "F03",row),labels[i])
            np.testing.assert_array_equal(np.sort(x[::2]),np.sort(x[1::2]))
        for n in (0,4,8,16):
            shorter = tests[f"fresh-{n}"][0][:,:-4]
            np.testing.assert_array_equal(shorter,tests["fresh-32"][0][:,:shorter.shape[1]])

    @needs_fixture("delay-intervention.json", "iteration-budget.json")
    def test_evidence(self):
        root = Path(__file__).with_name("evidence")
        old = json.loads((root/"iteration-budget.json").read_text())
        report = json.loads((root/"delay-intervention.json").read_text())
        train, _, tests = corpora()
        for key, x in {**train,**{k:v[0] for k,v in tests.items()}}.items():
            self.assertEqual(report["hashes"][key],sha256(x.tobytes()).hexdigest())
        self.assertEqual(report["hashes"]["original-16"],old["hashes"]["delayed"])
        for mode, runs in report["results"].items():
            for run, reference in zip(runs,old["results"],strict=True):
                for name, group in run.items():
                    _, y, families = tests[name]
                    for arm,row in group["arms"].items():
                        errors = row["errors"]
                        self.assertEqual(errors,sorted(set(errors)))
                        self.assertTrue(all(0 <= i < len(y) for i in errors))
                        predictions = y.copy()
                        predictions[errors] = 1-y[errors]
                        self.assertEqual(row["score"],measures(predictions,y,families))
                        if mode=="short" and name=="original-16":
                            self.assertEqual(errors,reference["groups"]["delayed"][arm]["errors"])
