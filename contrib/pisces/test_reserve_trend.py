"""Replay a sudden decline inside a previously safe sampling interval."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from idle_memory_replay import prepare
from ledger import Ledger
from study_reserve import StudyLimits, StudyReserve


def trial(channel, drop):
    db = Ledger(":memory:", attention="idle-memory")
    with closing(db.db), patch("study_reserve.time.monotonic", return_value=2.5):
        prepare(db, 1)
        db.idle_choice = True
        limits = db.study_reserve = StudyLimits(".", 100, 100)
        for guard in limits.guards.values():
            for t in range(3):
                guard.observe(t, (170-t)*2**20)
            guard.measure = lambda: 168*2**20
        now = int(time.time())
        view = db.snapshot("timer", now)
        proposal = db.propose(view, decision_for(decision_view(view), "script"), now)
        selected = limits.guards[channel]
        selected.measure = lambda: (168-drop)*2**20
        receipt = db.settle(proposal["id"], now)
        return dict(action=proposal["action"], status=receipt["status"], reason=receipt.get("reason"),
                    reading=selected.latest, other_paused=any(g.paused for g in limits.guards.values() if g is not selected))


def study():
    return {channel: {str(drop): trial(channel, drop) for drop in (0, 7, 8, 9, 68)}
            for channel in ("study_reserve", "study_memory")}


class AdmissionTrend(unittest.TestCase):
    @needs_fixture("reserve-trend.json")
    def test_both_channels(self):
        rows = study()
        for cases in rows.values():
            for amount, row in cases.items():
                self.assertEqual(row["action"], "explore")
                self.assertFalse(row["other_paused"])
                self.assertEqual(row["status"], "rejected" if int(amount)>=8 else "applied")
            self.assertEqual(cases["8"]["reason"], "study_paused")
            self.assertEqual(cases["8"]["reading"]["projected_free_60s"], 100*2**20)
            self.assertEqual(cases["68"]["reading"]["reason"], "reserve_reached")
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("reserve-trend.json").read_text()))

    def test_no_double_count(self):
        guard = StudyReserve(".", 100)
        guard.observe(0, 170)
        guard.measure = lambda: 109
        with patch("study_reserve.time.monotonic", return_value=.5):
            self.assertEqual(guard.poll(admission=True)["reason"], "insufficient_history")
        guard = StudyReserve(".", 100)
        for t in range(3):
            guard.observe(t, 170-t)
        with patch("study_reserve.time.monotonic", return_value=2.5):
            for free in (163, 161, 176, 161):
                guard.measure = lambda: free
                row = guard.poll(admission=True)
                self.assertEqual(row["projected_free_60s"], free-60)
                self.assertFalse(row["pause_study"])
        self.assertEqual(len(guard.samples), 3)

    def test_recovery(self):
        guard = StudyReserve(".", 100)
        for t in range(3):
            guard.observe(t, 170-t)
        guard.measure = lambda: 160
        with patch("study_reserve.time.monotonic", return_value=2.5):
            self.assertTrue(guard.poll(admission=True)["pause_study"])
            guard.measure = lambda: 200
            self.assertTrue(guard.poll(admission=True)["pause_study"])
        self.assertTrue(guard.observe(3, 200)["pause_study"])
        self.assertFalse(guard.observe(4, 200)["pause_study"])


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
