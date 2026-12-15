"""Intervene between planning and admission inside the sampling interval."""
from contextlib import closing
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from forecast_inquiry import history
from idle_memory_replay import prepare
from idle_study import recent, study_once
from ledger import Ledger
from study_reserve import StudyLimits, StudyReserve


class Admission(unittest.TestCase):
    def test_between_samples(self):
        for groups, action in ((1, "explore"), (3, "associate"), (6, "reflect")):
            for channel in ("study_reserve", "study_memory"):
                with self.subTest(groups=groups, channel=channel):
                    db = Ledger(":memory:", attention="idle-memory")
                    with closing(db.db), patch("study_reserve.time.monotonic", return_value=1):
                        db.idle_choice = True
                        prepare(db, groups)
                        limits = db.study_reserve = StudyLimits(".", 1, 1)
                        for guard in limits.guards.values():
                            guard.observe(1, 4*2**20)
                            guard.measure = lambda: 4*2**20
                        now = int(time.time())
                        view = db.snapshot("timer", now)
                        candidate = db.propose(view, decision_for(decision_view(view), "script"), now)
                        self.assertEqual(candidate["action"], action)
                        limits.guards[channel].measure = lambda: 2**20
                        self.assertFalse(limits.poll()["pause_study"])
                        receipt = db.settle(candidate["id"], now)
                        self.assertEqual(receipt["status"], "rejected")
                        self.assertTrue(limits.status()[channel]["pause_study"])
                        self.assertFalse(history(db))

    def test_real_tmpfs_with_fixed_sample_time(self):
        mib = 2**20
        with tempfile.TemporaryFile(dir="/dev/shm") as filler:
            free = shutil.disk_usage("/dev/shm").free
            if free < 512*mib:
                self.skipTest("insufficient headroom for temporary fixture")
            guard = StudyReserve("/dev/shm", free-68*mib)
            with patch("study_reserve.time.monotonic", return_value=1):
                self.assertFalse(guard.poll()["pause_study"])
                filler.write(bytes(72*mib))
                filler.flush()
                self.assertFalse(guard.poll()["pause_study"])
                self.assertEqual(guard.poll(admission=True)["reason"], "reserve_reached")

    def test_read_failure(self):
        db = Ledger(":memory:")
        with closing(db.db), patch("study_reserve.time.monotonic", return_value=1):
            limits = db.study_reserve = StudyLimits(".", 1, None)
            limits.guards["study_reserve"].observe(1, 4*2**20)
            with patch("study_reserve.shutil.disk_usage", side_effect=OSError):
                study_once(db, 1, dict(candidate="explicit", action="research", status="proposed"))
            self.assertFalse(recent(db))
            self.assertTrue(limits.status()["study_reserve"]["pause_study"])

    def test_safe_rechecks_preserve_trend(self):
        guard = StudyLimits(".", 1, None).guards["study_reserve"]
        for t in range(3):
            guard.observe(t, 4*2**20)
        samples = list(guard.samples)
        with patch("study_reserve.time.monotonic", return_value=2.5):
            guard.measure = lambda: 4*2**20
            for _ in range(5):
                self.assertFalse(guard.poll(admission=True)["pause_study"])
        self.assertEqual(list(guard.samples), samples)
