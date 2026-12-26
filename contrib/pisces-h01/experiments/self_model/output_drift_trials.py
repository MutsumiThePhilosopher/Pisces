"""Compare one contrary usage receipt against a high median estimate."""
import json
from pathlib import Path

from .output_cost_trials import OutputCostFixture


class OutputDriftTrials(OutputCostFixture):
    protocol = json.loads(Path(__file__).with_name("output-drift-protocol.json").read_text())
    native_training = False

    def test_stable_high(self):
        self.exercise("stable_high")

    def test_sustained_drop(self):
        self.exercise("sustained_drop")

    def test_rebound(self):
        self.exercise("rebound")

    def test_no_broadcast(self):
        self.exercise("no_broadcast")

    def test_normal_low(self):
        self.exercise("normal_low")
