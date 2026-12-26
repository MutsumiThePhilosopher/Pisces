"""Use exactly the same bounded workspace with and without a grounded competitor."""
import json
from pathlib import Path

from . import output_drift_trials


class OutputDriftCapacityTrials(output_drift_trials.OutputDriftTrials):
    protocol = json.loads(Path(__file__).with_name("output-drift-capacity-protocol.json").read_text())

    def test_no_competing_nominee(self):
        self.exercise("no_competing_nominee")
