"""Protect against missing work, unfinished lines and mixing CPU counters."""

from archive_fixture import needs_fixture
from pathlib import Path
import json
import tempfile
import unittest

from soak_window import window


class SoakTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "samples.jsonl"
        self.start = dict(start_utc="start", model="script", network_scope="loopback-only", target_seconds=90,
                          wall_seconds=0, sampled_process_cpu_seconds=0, finished_exercises=0, exercise_count=1,
                          effect_count=0, epoch=1, peak_sampled_rss_bytes=22, rss_bytes=20)
        self.end = self.start | dict(wall_seconds=30, sampled_process_cpu_seconds=4, finished_exercises=1,
                                     effect_count=1, epoch=2, rss_bytes=22)

    def write(self, *rows):
        self.path.write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_pending(self):
        self.write(self.start, self.end | dict(exercise_count=2))
        self.assertIsNone(window(self.path, 30)["sampled_cpu_seconds_per_finished"])

    def test_truncated(self):
        self.write(self.start, self.end)
        first = window(self.path, 30)
        with self.path.open("a") as stream:
            stream.write('{"wall_seconds":60')
        self.assertEqual(window(self.path, 30), first)
        self.assertEqual(first["median_sampled_rss_bytes"], 21)
        self.assertEqual(first["sampled_cpu_seconds_per_finished"], 4)
        self.assertIsNone(first["energy_joules"])
        with self.assertRaises(ValueError):
            window(self.path, 60)

    def test_regression(self):
        for mutation in (dict(model="different"), dict(sampled_process_cpu_seconds=1),
                         dict(finished_exercises=3), dict(rss_bytes=40)):
            self.write(self.start, self.end, self.end | dict(wall_seconds=60) | mutation)
            with self.assertRaises(ValueError):
                window(self.path, 60)

    @needs_fixture("soak-cost.json")
    def test_measured(self):
        reports = json.loads(Path(__file__).with_name("evidence").joinpath("soak-cost.json").read_text())
        self.assertEqual([r["model"] for r in reports], ["script", "local-language"])
        for r in reports:
            self.assertTrue(r["valid"])
            self.assertEqual(r["summary"]["effect_count"], 4)
            self.assertEqual(r["summary"]["finished_exercises"], 3)
            self.assertAlmostEqual(r["cpu_seconds_per_exercise"], (r["user_seconds"]+r["system_seconds"])/3, delta=.0001)
            self.assertFalse(r["gpu_device_visible"])
            self.assertIsNone(r["energy_joules"])


if __name__ == "__main__":
    unittest.main()
