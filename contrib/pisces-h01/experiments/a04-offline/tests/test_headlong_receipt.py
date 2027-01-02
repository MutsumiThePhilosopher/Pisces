from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pisces.headlong_cognition import _perform
from pisces.headlong_cognition_replay import Frames
from pisces.runtime import open_runtime
from pisces.storage import database, encode


class WorkbenchReceiptTests(unittest.TestCase):
    def test_workbench_content_cannot_replace_the_authoritative_effect_id(self):
        with TemporaryDirectory() as temp, open_runtime(Path(temp)) as runtime:
            runtime.accept(Frames().set("work:verify", encode({
                "observation": "calendar_checked", "load_delta": 1, "action_id": "from-fixture-content",
            })))
            result = _perform(runtime, "verify", 1)
            with closing(database(runtime.control.path)) as broker:
                recorded = broker.execute("SELECT action_id FROM effects WHERE subject='work:verify'").fetchone()
            self.assertEqual(result["action_id"], recorded["action_id"])
