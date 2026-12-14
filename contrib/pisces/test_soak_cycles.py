"""Counterexamples for a regular, planned-restart sampling cohort."""
from archive_fixture import needs_fixture
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from soak_cycles import validate
from soak_window import window


def samples():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    def stamp(i):
        return (start+timedelta(seconds=i*30)).isoformat()
    restart = dict(utc=stamp(20), reason="planned_kill", downtime_seconds=.8)
    return [dict(start_utc=stamp(0), last_sample_utc=stamp(i), wall_seconds=i*30, receipts=i,
                 epoch=1+int(i>=20), restarts=[restart.copy()] if i>=20 else [], model="script",
                 rss_bytes=10, peak_sampled_rss_bytes=11, sampled_process_cpu_seconds=i/10,
                 network_scope="loopback-only", target_seconds=86400, exercise_count=i//10+1,
                 finished_exercises=(i+9)//10, effect_count=(i+9)//10) for i in range(72)]


def faults():
    original = samples()
    for name, index, edits in (("changed_history", 25, dict(restarts=[])),
                               ("clock_jump", 32, dict(last_sample_utc=original[35]["last_sample_utc"])),
                               ("lost_receipts", 46, dict(receipts=3)),
                               ("negative_cpu", 0, dict(sampled_process_cpu_seconds=-1)),
                               ("shifted", 42, dict(wall_seconds=42*30+6))):
        rows = deepcopy(original)
        rows[index].update(edits)
        yield name, rows
    yield "missing", original[:13]+original[14:]


class CycleTests(unittest.TestCase):
    def test_controls(self):
        validate(samples())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"samples.jsonl"
            for name, rows in faults():
                with self.subTest(name=name):
                    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                    # The generic prefix reader does not impose this cohort's cadence.
                    self.assertEqual(window(path, 2130)["last_sample"]["finished_exercises"], 8)
                    with self.assertRaises(ValueError):
                        validate(rows)

    def test_bad_restart(self):
        for change in (dict(reason="unexpected_exit"), dict(downtime_seconds=45),
                       dict(utc=samples()[30]["last_sample_utc"])):
            rows = samples()
            for row in rows[20:]:
                row["restarts"][0].update(change)
            with self.assertRaisesRegex(ValueError, "invalid restart"):
                validate(rows)

    @needs_fixture("soak-cycles.json")
    def test_archived(self):
        data = json.loads(Path(__file__).with_name("evidence").joinpath("soak-cycles.json").read_bytes())
        self.assertEqual(len({r["samples_sha256"] for r in data}), 3)
        self.assertEqual(len({r["ledger_sha256"] for r in data}), 3)
        for run in data:
            self.assertIsNone(run["energy_joules"])
            self.assertEqual([c["exercise"] for c in run["cycles"]], list(range(2,9)))
            for cycle in run["cycles"]:
                n = cycle["exercise"]
                self.assertEqual(cycle["effects"], 2-n%2)
                self.assertEqual(cycle["restart"], n == 3)
                self.assertGreater(cycle["sampled_cpu_seconds"], 0)
                self.assertLess(abs(cycle["seconds"]-300), 5)
