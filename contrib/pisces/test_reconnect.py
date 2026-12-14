"""Local batch replay, version rollover and privacy boundaries."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from perspective_inbox import reconnect
from reconnect_replay import replay
from test_perspective import scenario, update


class InboxTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"view.sqlite3"
        self.frame, self.who = scenario()
        self.rows = self.frame.pop("history")

    def action(self, batch, **changes):
        return reconnect(self.path, self.frame | changes, batch)["action"]

    @needs_fixture("perspective-reconnect.json")
    def test_replay(self):
        results = replay()
        expected = Path(__file__).with_name("evidence")/"perspective-reconnect.json"
        self.assertEqual(results, json.loads(expected.read_text()))
        for case, trials in results.items():
            self.assertEqual(len(trials), 6)
            for row in trials:
                if case in ("withdraw","tie"):
                    self.assertEqual(row["final_only"], ["handoff","rejected"])
                    self.assertEqual(row["retained"], ["hold","held"])
                elif case in ("private","revoked"):
                    self.assertEqual(row["retained"], ["handoff","rejected"])
                else:
                    self.assertEqual(row["retained"], ["handoff","applied"])

    def test_scope(self):
        self.assertEqual(self.action(self.rows), "handoff")
        self.assertEqual(self.action([], viewer="elsewhere"), "share")
        self.assertEqual(self.action([], plan=self.frame["plan"] | dict(id="other")), "share")
        self.assertEqual(self.action([], participants=[self.who, "other"]), "hold")
        self.assertEqual(self.action([], permissions=dict(ask=[],share=[],handoff=False)), "hold")
        self.assertEqual(self.action([]), "handoff")
        newer = self.frame["plan"] | dict(version=3)
        self.assertEqual(self.action(self.rows, plan=newer), "share")
        self.assertEqual(self.action(self.rows), "hold")
        self.assertEqual(self.action([], plan=newer), "share")

    def test_filter_and_renew(self):
        withdrawal = update(self.frame, self.who, "choice", 3, answer="withdraw")
        rejected = [withdrawal | change for change in (
            dict(audience="coordinator"), dict(verified=1), dict(plan="elsewhere"),
            dict(author="other"), dict(sequence=True), dict(audience=[self.who]))]
        self.assertEqual(self.action(self.rows*5 + rejected), "handoff")
        self.assertEqual(self.action([withdrawal]), "hold")
        self.assertEqual(self.action(self.rows*3), "hold")
        ready = update(self.frame, self.who, "seen", 4, ready=True)
        self.assertEqual(self.action([ready]), "hold")
        self.assertEqual(self.action([update(self.frame,self.who,"choice",5,answer="accept")]), "handoff")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM evidence").fetchone()[0], 4)

    def test_rollback(self):
        self.assertEqual(self.action(self.rows), "handoff")
        def interrupted():
            yield update(self.frame, self.who, "choice", 3, answer="withdraw")
            raise ConnectionError
        with self.assertRaises(ConnectionError):
            self.action(interrupted())
        self.assertEqual(self.action([]), "hold")
        self.assertEqual(self.action(self.rows), "hold")
        withdrawal = update(self.frame, self.who, "choice", 3, answer="withdraw")
        self.assertEqual(reconnect(self.path, self.frame, self.rows+[withdrawal], resync=True)["action"], "hold")
        self.assertEqual(self.action([update(self.frame,self.who,"choice",4,answer="accept")]), "handoff")

    def test_writer_exit(self):
        import subprocess
        import sys
        self.assertEqual(self.action(self.rows), "handoff")
        worker = """
import os, sys
from perspective_inbox import reconnect
from test_perspective import scenario, update
frame, who = scenario()
def stream():
    yield update(frame, who, 'choice', 3, answer='withdraw')
    os._exit(86)
reconnect(sys.argv[1], frame, stream())
"""
        result = subprocess.run([sys.executable, "-c", worker, self.path],
                                cwd=Path(__file__).parent, timeout=10)
        self.assertEqual(result.returncode, 86)
        self.assertEqual(self.action(self.rows), "hold")
        self.assertEqual(self.action([], viewer="other"), "share")
        # The withdrawal yielded before os._exit must outlive the process.
        self.assertEqual(reconnect(self.path, self.frame, self.rows, resync=True)["action"], "hold")
        self.assertEqual(self.action([]), "hold")
        newer = update(self.frame, self.who, "choice", 4, answer="accept")
        self.assertEqual(reconnect(self.path, self.frame, self.rows+[newer], resync=True)["action"],
                         "handoff")

    @needs_fixture("recovery-after.json", "recovery-before.json")
    def test_claimed_refresh(self):
        from recovery_replay import replay as recover
        evidence = Path(__file__).with_name("evidence")
        previous = json.loads((evidence/"recovery-before.json").read_text())
        current = recover()
        self.assertEqual(current, json.loads((evidence/"recovery-after.json").read_text()))
        for case, actions in current.items():
            final = "handoff" if case in ("renewed", "unchanged") else "hold"
            self.assertEqual(actions, ["handoff", "hold", final, final])
            if case in ("empty", "one_party", "old", "tie"):
                self.assertEqual(previous[case][2:], ["handoff", "handoff"])

    def test_refresh_excludes_unverified_and_private(self):
        self.assertEqual(self.action(self.rows), "handoff")
        for change in (dict(verified=False), dict(audience=[self.who]), dict(plan="other"),
                       dict(sequence=0), dict(author="courier")):
            rows = [r | change if r["subject"] == self.who and r["kind"] == "choice" else r
                    for r in self.rows]
            self.assertEqual(reconnect(self.path, self.frame, rows, resync=True)["action"], "hold")
            self.assertEqual(self.action(self.rows), "hold")
        self.assertEqual(reconnect(self.path, self.frame, self.rows, resync=True)["action"], "handoff")

    def test_superseded_reader(self):
        self.assertEqual(self.action(self.rows), "handoff")
        withdrawal = update(self.frame, self.who, "choice", 3, answer="withdraw")
        acceptance = update(self.frame, self.who, "choice", 4, answer="accept")

        def delayed():
            yield withdrawal
            # A second coordinator takes ownership while the first awaits input.
            result = reconnect(self.path, self.frame, self.rows+[withdrawal], resync=True)
            self.assertEqual(result["action"], "hold")
            yield acceptance

        self.assertEqual(self.action(delayed()), "hold")
        self.assertEqual(self.action([]), "hold")
        self.assertEqual(self.action([acceptance]), "handoff")

    def test_blocked_upgrade_cannot_mix_versions(self):
        future = self.frame["plan"] | dict(version=3)

        def paused():
            yield self.rows[0]
            self.assertEqual(self.action([], plan=future), "hold")
            yield from self.rows[1:]

        self.assertEqual(self.action(paused()), "handoff")
        self.assertEqual(self.action([], plan=future), "share")
        self.assertEqual(self.action(self.rows), "hold")
