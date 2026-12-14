"""Exercise memory admission without exhausting RAM."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from study_reserve import StudyLimits, memory_headroom
from test_replay import Instance
from test_study_reserve import wake, MIB


class MemoryTests(unittest.TestCase):
    def test_visible_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"self").mkdir()
            (root/"self/cgroup").write_text("0::/leaf\n")
            (root/"meminfo").write_text("MemAvailable: 3 kB\n")
            leaf = root/"leaf"
            leaf.mkdir()
            for g in (leaf, root):
                for name in ("memory.max", "memory.high"):
                    (g/name).write_text("max")
                (g/"memory.current").write_text("250")
            self.assertEqual(memory_headroom(root, root), 3072)
            (root/"memory.max").write_text("1000")
            self.assertEqual(memory_headroom(root, root), 750)
            (leaf/"memory.high").write_text("500")
            self.assertEqual(memory_headroom(root, root), 250)
            (leaf/"memory.current").write_text("501")
            self.assertEqual(memory_headroom(root, root), 0)
            (leaf/"memory.current").write_text("-1")
            with self.assertRaises(ValueError):
                memory_headroom(root, root)
            (root/"self/cgroup").write_text("0::/../other")
            with self.assertRaises(ValueError):
                memory_headroom(root, root)

    def test_missing(self):
        limits = StudyLimits(".", 1, 1)
        with patch("study_reserve.memory_headroom", side_effect=OSError):
            self.assertTrue(limits.poll()["pause_study"])
        self.assertEqual(limits.status()["study_memory"]["reason"], "measurement_unavailable")
        self.assertFalse(limits.status()["study_reserve"]["pause_study"])

    @needs_fixture("attention-transfer.json", "document-exploration.json", "ps15-sweep.json")
    def test_native_limits(self):
        results = {}
        for label, disk, memory in (("baseline", None, None), ("memory", 1, 10**8),
                                    ("disk", 10**8, 1), ("clear", 1, 1)):
            with tempfile.TemporaryDirectory() as root, closing(Instance(Path(root))) as run:
                run.start(idle_study=True, study_reserve_mib=disk, study_memory_mib=memory)
                run.receipt(run.candidate(trigger="startup"))
                count = wake(run)
                status = run.ask("status")
                results[label] = dict(count=count, disk=status.get("study_reserve"), memory=status.get("study_memory"))
                self.assertEqual(count, 2 if label in ("baseline","clear") else 0)
                self.assertEqual(run.ask("stop")["status"], "stopping")
                self.assertEqual(run.process.wait(timeout=15), 0)
        print(json.dumps(results), flush=True)


def burst():
    with tempfile.TemporaryDirectory() as root, closing(Instance(Path(root))) as run:
        reserve = memory_headroom()//MIB - 256
        if reserve < 512:
            raise RuntimeError("insufficient headroom")
        run.start(idle_study=True, study_memory_mib=reserve)
        before = run.wait(lambda s: s["study_memory"] if s["studies"] else None)
        time.sleep(2.2)
        filler = bytearray(64*MIB)
        busy = run.wait(lambda s: s["study_memory"] if s["study_memory"]["pause_study"] else None, timeout=5)
        during = wake(run)
        del filler
        after = run.wait(lambda s: s["study_memory"] if not s["study_memory"]["pause_study"] else None, timeout=24)
        count = wake(run)
        print(json.dumps(dict(before=before, busy=busy, recovered=after, study_counts=[1,during,count])), flush=True)


if __name__ == "__main__":
    burst()
