"""Changing conversation state while a reconnect iterator waits for input."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from perspective import propose, reports
from perspective_inbox import reconnect
from test_perspective import scenario, update


class ConversationScope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "inbox"
        self.frame, self.person = scenario()
        self.rows = self.frame.pop("history")

    def action(self, rows):
        return reconnect(self.db, self.frame, rows)["action"]

    def test_temporary_roster_change(self):
        self.assertEqual(self.action(self.rows), "handoff")
        people = self.frame["participants"]
        index = people.index(self.person)

        def stream():
            people[index] = "substitute"
            yield update(self.frame, self.person, "choice", 3, answer="withdraw")
            people[index] = self.person

        self.assertEqual(self.action(stream()), "hold")
        self.assertEqual(self.action(self.rows), "hold")
        self.assertEqual(self.action([update(self.frame, self.person, "choice", 4, answer="accept")]),
                         "handoff")

    def test_switch_while_waiting(self):
        for key, value in (("viewer", "another"), ("participants", ["other", self.person]),
                           ("plan", self.frame["plan"] | dict(version=3))):
            with self.subTest(field=key):
                before = deepcopy(self.frame)

                def stream():
                    yield from self.rows
                    self.frame[key] = value

                result = self.action(stream())
                self.frame = before
                self.assertEqual(result, "hold")
                self.assertEqual(self.action([]), "handoff")

    def test_grant_change_needs_fresh_call(self):
        permissions = self.frame["permissions"]
        for initial in (False, True):
            permissions["handoff"] = initial

            def stream():
                yield from self.rows
                permissions["handoff"] = not initial

            self.assertEqual(self.action(stream()), "hold")
            self.assertEqual(self.action([]), "hold" if initial else "handoff")

    def test_string_audience_cannot_confirm(self):
        rows = [r | dict(audience="coordinator-backup")
                if r["author"] == self.person and r["kind"] == "choice" else r for r in self.rows]
        packet = dict(self.frame, history=rows)
        self.assertEqual(propose(packet, reports(packet))["action"], "ask")
        self.assertEqual(self.action(rows), "ask")

    def test_malformed_grants(self):
        for value in (1, "false"):
            self.frame["permissions"]["handoff"] = value
            self.assertEqual(self.action(self.rows), "hold")
        self.frame["permissions"].update(share=self.person+"-backup", ask=self.person+"-backup")
        packet = dict(self.frame, history=[r for r in self.rows if r["author"] != self.person])
        self.assertEqual(propose(packet, reports(packet))["action"], "hold")

    def test_grant_type_change(self):
        def stream():
            yield from self.rows
            self.frame["permissions"]["handoff"] = 1

        self.assertEqual(self.action(stream()), "hold")

    def test_visible_decline_survives_viewer_switch(self):
        self.assertEqual(self.action(self.rows), "handoff")
        viewer = self.frame["viewer"]

        def stream():
            self.frame["viewer"] = "other"
            yield update(self.frame, self.person, "choice", 3, answer="decline")

        self.assertEqual(self.action(stream()), "hold")
        self.assertEqual(self.action([]), "share")
        self.frame["viewer"] = viewer
        self.assertEqual(self.action(self.rows), "hold")
