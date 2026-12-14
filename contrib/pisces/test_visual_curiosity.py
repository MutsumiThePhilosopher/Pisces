"""Counterfactual visual histories and passive guest observations."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from curiosity_replay import trial, guest_summary
from vm_senses import GuestView


class CuriosityTests(unittest.TestCase):
    def test_history(self):
        for swap in (False, True):
            report = trial(11, swap=swap)
            self.assertGreater(report["new"], 0)
            self.assertEqual(report["new"], report["correct"])
            self.assertFalse(report["familiar"] or report["noise"] or report["late"])

    def test_stop(self):
        self.assertFalse(trial(18, shuffle=True))
        self.assertFalse(trial(18, cost=.3))

    def test_small_change(self):
        with tempfile.TemporaryDirectory() as root:
            paths = []
            for i in range(2):
                frame = np.zeros((24, 24, 3), np.uint8)
                frame[4:6, 4:6] = i*255
                paths.append(Path(root)/f"{i}.png")
                Image.fromarray(frame).save(paths[-1])
            self.assertEqual(guest_summary(paths)["varying_binary_tiles"], 1)

    def test_guest_check(self):
        with tempfile.TemporaryDirectory() as root:
            view = GuestView()
            path = Path(root)/"frame.png"
            for step in range(40):
                Image.fromarray(np.full((24, 24, 3), 255*(step//2 % 2), np.uint8)).save(path)
                row = view.see(path)
                if row["probe"]:
                    break
            self.assertTrue(row["probe"])
            target = row["probe"]
            Image.new("RGB", (24, 24), "white" if not target["predicted"] else "black").save(path)
            result = view.see(path)["check"]
            self.assertEqual(result["tile"], target["tile"])
            self.assertNotEqual(result["actual"], result["predicted"])
            Image.new("RGB", (48, 24)).save(path)
            self.assertIsNone(view.see(path)["check"])


if __name__ == "__main__":
    unittest.main()
