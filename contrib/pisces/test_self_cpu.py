"""Intervene on CPU visibility with unchanged notes, options and permissions."""

from contextlib import closing
import json
import time
import unittest
from unittest.mock import patch

from attention_replay import seed, settle
from ledger import Ledger
from self_cpu import ProcessCPU
from test_replay import instance


class SelfCPUTests(unittest.TestCase):
    def test_window(self):
        with patch("time.monotonic_ns", side_effect=[0, 100, 300, 400, 3000, 3300]), \
             patch("time.process_time_ns", side_effect=[0, 10, 400, 401, 500, 501]), \
             patch.object(ProcessCPU, "MIN_NS", 250), patch.object(ProcessCPU, "MAX_NS", 2000):
            meter = ProcessCPU(1)
            self.assertIsNone(meter.poll(1))
            reading = meter.poll(1)
            self.assertEqual(reading["cpu_busy_pct"], 100)
            self.assertEqual(meter.poll(1), reading)
            self.assertIsNone(meter.poll(4))
            self.assertEqual(meter.poll(4)["cpu_busy_pct"], 0)

    def test_real_cpu(self):
        report = []
        for busy in (False, True, False):
            ledger = Ledger(":memory:", attention="self-cpu")
            with closing(ledger.db):
                now = int(time.time())
                seed(ledger, 0 if busy else 100, now=now)
                if busy:
                    until = time.monotonic() + .4
                    while time.monotonic() < until:
                        pass
                else:
                    time.sleep(.4)
                now = int(time.time())
                result = settle(ledger, now)
                reading = result["workspace"]["measurement"]
                self.assertEqual(reading["origin"], "controller_process")
                self.assertEqual(result["status"], "applied")
                self.assertEqual(result["action"], "rest" if busy else "associate")
                control = Ledger(":memory:", attention="no-load")
                with closing(control.db), patch.object(control, "resource", return_value=reading):
                    seed(control, 0 if busy else 100, now=now)
                    masked = settle(control, now)
                self.assertEqual(masked["legal"], result["legal"])
                self.assertIsNone(masked["workspace"]["measurement"])
                self.assertEqual(masked["status"], "applied")
                self.assertEqual(masked["action"], "associate")
                report.append(dict(reading=reading, action=result["action"], masked=masked["action"]))
        print(json.dumps(report))

    def test_native_wake(self):
        with instance("self-cpu") as run:
            run.start(attention="self-cpu")
            run.receipt(run.candidate(trigger="startup", epoch=1))
            time.sleep(.55)
            view = run.ask("snapshot", trigger="timer")["snapshot"]
            reading = view["workspace"]["measurement"]
            self.assertEqual(reading["origin"], "controller_process")
            self.assertTrue(reading["id"].startswith("self-cpu:1:"))
            run.kill()
            run.start(attention="self-cpu")
            run.receipt(run.candidate(trigger="startup", epoch=2))
            time.sleep(.55)
            view = run.ask("snapshot", trigger="timer")["snapshot"]
            self.assertTrue(view["workspace"]["measurement"]["id"].startswith("self-cpu:2:"))


if __name__ == "__main__":
    unittest.main()
