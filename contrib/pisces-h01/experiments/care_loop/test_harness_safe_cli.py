import tempfile,unittest
from pathlib import Path
from .harness import demo
from .harness_safe import Checkpoint
from .harness_safe_cli import safe_demo,replay

class SafeCLITest(unittest.TestCase):
    def test_legacy_exact_outcomes_and_durable_resume(self):
        with tempfile.TemporaryDirectory() as root,tempfile.TemporaryDirectory() as legacy:
            old=demo(Path(legacy)/"legacy.jsonl")
            new=safe_demo(root)
            self.assertEqual({k:new[k] for k in old},old)
            self.assertEqual(len(new["restart_checkpoints"]),3)
            path=Path(root)/"journal.jsonl";raw=path.read_bytes()
            self.assertEqual(raw,(Path(legacy)/"legacy.jsonl").read_bytes())
            cp=Checkpoint(**new["checkpoint"])
            self.assertEqual(replay(root,"journal.jsonl",cp),{k:v for k,v in new.items() if k!="restart_checkpoints"})
            self.assertEqual(path.read_bytes(),raw)
            with self.assertRaises(FileExistsError):safe_demo(root)
            path.write_bytes(b"".join(raw.splitlines(keepends=True)[:-1]))
            with self.assertRaises(ValueError):replay(root,"journal.jsonl",cp)
    def test_demo_path_escape_rejected_before_creation(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("../escape","/tmp/escape","sub/file","a\\b"):
                with self.assertRaises(ValueError):safe_demo(root,name)
            self.assertEqual(list(Path(root).iterdir()),[])
