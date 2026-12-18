"""Observe native dispatch deadlines, without advancing or mocking the clock."""
import json
import tempfile
import unittest

from native import Native, until
from test_dispatch import h01, prepare, save
from pisces_h01 import budget
from pisces_h01.config import Control
from sandbox.profile import install


class Cadence(unittest.TestCase):
    def test_T01_profile_off_preserves_upstream_timing(self):
        for enabled, integrated in ((False, True), (True, False)):
            with self.subTest(enabled=enabled, integrated=integrated):
                with tempfile.TemporaryDirectory() as home, Native(home) as n:
                    c = Control.create(n.home / "private", n.id, n.root, dict(h01_enabled=enabled))
                    n.env["MONOLITH_BACKOFF_FACTOR"] = "3"
                    before = {k: v for k, v in n.env.items() if k.startswith("MONOLITH_")}
                    install(n, c, integrated=integrated)
                    self.assertNotIn("HEADLONG_H01_HOOK", n.env)
                    self.assertEqual(before, {k: v for k, v in n.env.items() if k.startswith("MONOLITH_")})

    def test_T09_fixed_native_idle_deadlines(self):
        with tempfile.TemporaryDirectory() as home, Native(home) as n:
            n.env["MONOLITH_BACKOFF_FACTOR"] = "7"
            c = prepare(n, "idle")
            self.assertEqual(n.env["MONOLITH_BACKOFF_FACTOR"], "1")
            n.start()
            n.append("observation", source="lab", content="Begin an idle interval")
            timer = n.run / "monolith.wake_at"
            state = n.run / "monolith_backoff_state.json"
            samples = []

            def armed():
                try:
                    with timer.open() as stream:
                        target = int(stream.read())
                        written = timer.stat().st_mtime
                    data = json.loads(state.read_text())
                except (FileNotFoundError, ValueError):
                    return None
                if data["level"] == 0 or samples and target <= samples[-1]["target"]:
                    return None
                return dict(target=target, written=written, delay=target-int(written),
                            level=data["level"], ticks=data["ticks_at_level"])

            for _ in range(3):
                sample = until(armed, 60, "new native idle deadline")
                # date +%s is sampled just before the file write, which can
                # straddle a second boundary. Measure delay, not model latency.
                self.assertIn(sample["delay"], (4, 5))
                self.assertEqual((sample["level"], sample["ticks"]), (1, 0))
                samples.append(sample)
            n.stop()
            budget.pause(c.directory)
            wakes = [r["wake"] for r in n.rows("shellm-run")]
            self.assertEqual(len(wakes), 4)
            self.assertEqual(wakes[1:], ["spontaneous/timer"] * 3)
            self.assertEqual(len(n.rows("idle")), 4)
            self.assertFalse(n.rows("error") or h01(n, "attention.wake"))
            save("t09-fixed-cadence.json", dict(samples=samples, wakes=wakes,
                                              extra_wakes=0, idle_steps=len(n.rows("idle"))), n)
