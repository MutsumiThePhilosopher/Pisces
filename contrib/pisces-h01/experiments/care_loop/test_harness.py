import tempfile,unittest
from pathlib import Path
from .harness import Journal,demo,summarize

class RecoveredHarness(unittest.TestCase):
    def test_actual_demo_replay_and_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"j.jsonl"
            report=demo(p)
            self.assertEqual(report,summarize(Journal(p)))
            self.assertTrue(any(s["actions"].get("succeeded",0) for s in report["scopes"].values()))
            self.assertTrue(any(s["actions"].get("declined",0) for s in report["scopes"].values()))
            self.assertTrue(all(not s["actions"] for s in report["scopes"].values() if s["revoked"]))
            with self.assertRaises(FileExistsError):Journal(p,True)
            with self.assertRaises(ValueError):Journal(p).add("tick","synthetic",{})
            q=Path(directory)/"truncated.jsonl";q.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):Journal(q)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"j.jsonl";j=Journal(p,True)
            j.add("tick","synthetic",{"at":1});j.close()
            p.write_bytes(p.read_bytes().replace(b'"at":1',b'"at":2'))
            with self.assertRaises(ValueError):Journal(p)
