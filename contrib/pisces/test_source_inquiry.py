from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from source_inquiry import Examples
from source_inquiry_replay import surprise, sweep


class SourceTests(unittest.TestCase):
    @needs_fixture("source-inquiry.json")
    def test_replay(self):
        folder = Path(__file__).with_name("evidence")
        report = sweep()
        self.assertEqual(report, json.loads((folder/"source-inquiry.json").read_text()))
        self.assertEqual(report["available"]["states"], {"matched": 64})
        for arm in ("denied", "withdrawn", "limited", "unseen", "revoked", "corrected"):
            self.assertEqual(report[arm]["states"], {"unknown": 64})
        self.assertEqual(report["collision"]["states"], {"wrong": 64})

    def test_confirmation(self):
        archive = Examples(2)
        archive.revise("a", 1, "one", {}, verified=False)
        self.assertIsNone(archive.confirmed_source("a"))
        archive.revise("a", 1, "one", {}, verified=True)
        archive.revise("a", 2, "two", {}, verified=True)
        self.assertEqual(archive.confirmed_source("a"), "two")
        archive.revise("a", 2, "one", {}, verified=True)
        archive.revise("a", 1, "one", {}, verified=True)
        self.assertIsNone(archive.confirmed_source("a"))

    def test_local_dispatch(self):
        archive = Examples(2)
        for i in range(8):
            archive.revise(i, 1, i%2, {"id":str(i), "k":str(i%2)}, verified=True)
        request, result = surprise(18)
        def read(event, key):
            self.assertEqual(key, "k")
            return dict(verified=True, event="other", probe=key, value="0")
        grants = lambda: {"k":1, "id":.01}
        row = archive.investigate("now", request, result, grants, read, 1)
        self.assertEqual(row["remaining"], 0)
        self.assertIsNone(row["hypothesis"])
        row = archive.investigate("now", dict(request, act=True), result, grants, self.fail, 1)
        self.assertEqual(row["probes"], [])
