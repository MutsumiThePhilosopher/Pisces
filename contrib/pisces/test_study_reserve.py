"""Exercise admission before an actual tmpfs reserve is crossed."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest

from study_reserve import StudyReserve
from test_replay import Instance

MIB = 2**20


def wake(run):
    current = run.ask("snapshot", trigger="timer")
    action = "research" if "research" in current["snapshot"]["options"] else "rest"
    result = run.ask("propose", ticket=current["ticket"], decision=dict(action=action, model="script", reason="Idle test"))
    assert run.receipt(result)["status"] == "applied"
    return len(run.ask("status")["studies"])


def trial(enabled):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root, closing(Instance(Path(root))) as run:
        reserve = shutil.disk_usage(root).free // MIB - 96
        if reserve < 256:
            raise RuntimeError("insufficient space for bounded fixture")
        run.start(idle_study=True, study_reserve_mib=reserve if enabled else None)
        run.wait(lambda s: s["studies"])
        time.sleep(2.1)
        with tempfile.TemporaryFile(dir=root) as filler:
            filler.write(bytes(24*MIB))
            filler.flush()
            if enabled:
                busy = run.wait(lambda s: s["study_reserve"] if s["study_reserve"]["pause_study"] else None,
                                timeout=4)
                assert busy["free_bytes"] > reserve*MIB >= busy["projected_free_60s"]
            else:
                busy = None
                time.sleep(1.4)
            during = wake(run)
        if enabled:
            recovered = run.wait(lambda s: s["study_reserve"] if not s["study_reserve"]["pause_study"] else None)
        else:
            recovered = None
        after = wake(run)
        assert run.ask("stop")["status"] == "stopping"
        assert run.process.wait(timeout=15) == 0
        return dict(busy=busy, recovered=recovered, study_counts=[1, during, after])


class ReserveTests(unittest.TestCase):
    @needs_fixture("attention-transfer.json", "document-exploration.json", "ps15-sweep.json")
    def test_real_shared_space(self):
        results = {name: trial(name == "forecast") for name in ("baseline", "forecast")}
        print(json.dumps(results), flush=True)
        self.assertEqual(results["baseline"]["study_counts"], [1, 2, 3])
        self.assertEqual(results["forecast"]["study_counts"], [1, 1, 2])

    def test_unknown_and_gap(self):
        guard = StudyReserve(".", 100)
        self.assertTrue(guard.observe(0, None)["pause_study"])
        self.assertTrue(guard.observe(1, 200)["pause_study"])
        self.assertTrue(guard.observe(3, 200)["pause_study"])
        self.assertTrue(guard.observe(15, 200)["pause_study"])
        self.assertTrue(guard.observe(17, 200)["pause_study"])
        self.assertFalse(guard.observe(18, 200)["pause_study"])

    def test_hysteresis(self):
        guard = StudyReserve(".", 100)
        self.assertEqual(guard.observe(1, 100)["reason"], "reserve_reached")
        for tick in range(2, 10):
            self.assertTrue(guard.observe(tick, 105)["pause_study"])
        self.assertTrue(guard.observe(10, 110)["pause_study"])
        self.assertFalse(guard.observe(11, 110)["pause_study"])

    def test_stop_under_pressure(self):
        with tempfile.TemporaryDirectory() as root, closing(Instance(Path(root))) as run:
            run.start(idle_study=True, study_reserve_mib=shutil.disk_usage(root).total//MIB+1)
            run.receipt(run.candidate(trigger="startup"))
            self.assertTrue(run.ask("status")["study_reserve"]["pause_study"])
            run.event("grant", "consent", {"action": "check", "allowed": True})
            run.event("health", "online", {"healthy": True})
            run.event("expectation", "due", {"due": int(time.time())-1, "label": "scheduled check"})
            check = run.candidate(action="check", expectation="due")
            self.assertEqual(run.receipt(check)["status"], "applied")
            self.assertEqual(run.ask("status")["studies"], [])
            self.assertEqual(run.ask("stop")["status"], "stopping")
            self.assertEqual(run.process.wait(timeout=15), 0)


if __name__ == "__main__":
    unittest.main()
