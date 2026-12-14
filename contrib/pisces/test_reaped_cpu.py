"""Pair controller-only decisions with decisions charged for waited children."""

from contextlib import closing
import json
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from attention import decision_view
from attention_replay import seed
from cognition import decision_for
from ledger import Ledger
from self_cpu import ProcessCPU
from test_replay import instance


def choose(db):
    now = int(time.time())
    snapshot = db.snapshot("timer", now)
    view = decision_view(snapshot)
    reading = view["workspace"]["measurement"]
    choice = db.propose(snapshot, decision_for(view, "script"), now)
    receipt = db.settle(choice["id"], now)
    return dict(action=receipt["action"], status=receipt["status"], pct=reading["cpu_busy_pct"],
                parent_ns=reading["process_cpu_ns"], child_ns=reading.get("reaped_cpu_ns"),
                wall_ns=reading["wall_ns"])


def experiment():
    parent = Ledger(":memory:", attention="self-cpu")
    combined = Ledger(":memory:", attention="reaped-cpu")
    with closing(parent.db), closing(combined.db):
        for db in (parent, combined):
            seed(db, 100, now=int(time.time()))
        report = {}
        # Hold the child alive after burning CPU. The counter cannot see it yet.
        code = """import sys, time
end = time.process_time() + .35
while time.process_time() < end:
    pass
print("done", flush=True)
sys.stdin.readline()
"""
        with subprocess.Popen([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE,
                              stdin=subprocess.PIPE, text=True) as child:
            try:
                assert child.stdout.readline().strip() == "done"
                report["before_wait"] = [choose(parent), choose(combined)]
            finally:
                child.communicate("\n", timeout=5)
        assert child.returncode == 0
        time.sleep(.32)
        report["after_wait"] = [choose(parent), choose(combined)]
        time.sleep(.32)
        report["next_window"] = [choose(parent), choose(combined)]
        return report


class ChildCPU(unittest.TestCase):
    def test_real_child(self):
        report = experiment()
        print(json.dumps(report))
        for pair in report.values():
            self.assertTrue(all(r["status"] == "applied" for r in pair))
        self.assertEqual([r["action"] for r in report["before_wait"]], ["associate", "associate"])
        self.assertEqual([r["action"] for r in report["after_wait"]], ["associate", "rest"])
        self.assertGreaterEqual(report["after_wait"][1]["child_ns"], 340_000_000)
        self.assertEqual(report["next_window"][1]["child_ns"], 0)
        self.assertEqual(report["next_window"][1]["action"], "associate")

    def test_discontinuity(self):
        with patch("self_cpu.reaped_ns", side_effect=[100, 110, 500, 400, 700, 700]), \
             patch("time.monotonic_ns", side_effect=[0, 100, 300, 600, 3100, 3400]), \
             patch("time.process_time_ns", return_value=0), \
             patch.object(ProcessCPU, "MIN_NS", 250), patch.object(ProcessCPU, "MAX_NS", 2000):
            meter = ProcessCPU(3, include_children=True)
            self.assertIsNone(meter.poll(1))
            sample = meter.poll(2)
            self.assertEqual((sample["reaped_cpu_ns"], sample["cpu_busy_pct"]), (400, 100))
            self.assertIsNone(meter.poll(3))
            self.assertIsNone(meter.poll(4))
            self.assertEqual(meter.poll(5)["cpu_busy_pct"], 0)

    def test_restart(self):
        with instance("reaped") as run:
            for epoch in (1, 2):
                run.start(attention="reaped-cpu")
                run.receipt(run.candidate(trigger="startup", epoch=epoch))
                time.sleep(.6)
                view = run.ask("snapshot", trigger="timer")["snapshot"]
                reading = view["workspace"]["measurement"]
                self.assertEqual(reading["origin"], "controller_and_reaped")
                self.assertTrue(reading["id"].startswith(f"reaped-cpu:{epoch}:"))
                if epoch == 1:
                    run.kill()


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
