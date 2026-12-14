from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from cue_revision import CueRevision
from cue_replay import experiment
from temporal_focus import TemporalFocus


class RevisionTests(unittest.TestCase):
    def setUp(self):
        prior = TemporalFocus()
        prior.centers[3].append(np.array([1., 0.]))
        self.policy = CueRevision(prior, bounded=True)
        self.rows = [dict(descriptor=v, strength=2.) for v in np.eye(2)]

    def test_no_inferred_feedback(self):
        proposal = self.policy.propose(self.rows, 3)
        with self.assertRaises(ValueError):
            self.policy.settle(True, True, verified=True)
        with self.assertRaises(ValueError):
            self.policy.propose(self.rows, 3)
        self.policy.settle(proposal["ticket"], False, verified=True)
        self.assertEqual(list(self.policy.recent[3, 0]), [False])
        self.assertFalse(self.policy.recent[3, 1])
        with self.assertRaises(ValueError):
            self.policy.settle(proposal["ticket"], True, verified=True)

    def test_uncertain_is_local(self):
        for _ in range(3):
            proposal = self.policy.propose(self.rows, 3)
            self.policy.settle(proposal["ticket"], True, verified=False)
        self.assertIsNone(self.policy.propose(self.rows, 3))
        self.assertFalse(self.policy.recent[3, 0])
        self.assertFalse(self.policy.recent[3, 1])
        self.assertIsNone(self.policy.propose([], 4))
        self.assertEqual(self.policy.propose(self.rows, 4)["mode"], "unresolved")

    @needs_fixture("cue-replay.json")
    def test_paired_replay(self):
        data = experiment()
        self.assertEqual(data, json.loads(Path(__file__).with_name("evidence").joinpath("cue-replay.json").read_text()))
        self.assertEqual(data["missing"]["bounded_trace"], data["unverified"]["bounded_trace"])
        self.assertGreater(data["reversal"]["summary"]["changed"]["adaptive"], 0)
        self.assertGreater(data["empty"]["summary"]["changed"]["skipped"], 0)


if __name__ == "__main__":
    unittest.main()
