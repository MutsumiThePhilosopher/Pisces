"""A controller reservation does not contact Slack. Only a submitted group starts spacing."""

import tempfile
import unittest
from pathlib import Path

from pisces_h01.codec import Rejected, canonical
from pisces_h01.config import write_private
from pisces_h01.continuity.journal import uuid4
from sandbox import slack_gate, slack_pair
from test_slack_pair import BINDING, OWNER, FakeWeb, synthetic


class InitiativeClock(unittest.TestCase):
    def setUp(self):
        self.now = 1796600000
        self.web = FakeWeb()
        self.instance = uuid4()
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = slack_pair.Store(directory / "pair", clock=lambda: self.now, rpc=self.web)
        store = self.enterContext(self.store.locked(creating=True))
        write_private(store.owner, canonical(OWNER).encode())
        write_private(store.creds, canonical(dict(
            token=synthetic(), binding=BINDING, after=f"{self.now}.000001"
        )).encode())
        self.reader = slack_gate.Inbox()
        self.exchange().begin(
            "reply", period_start=self.now - 4, inbox=self.reader, before_claim=lambda: None
        )
        self.mark = store.root / "initiative"

    def tearDown(self):
        self.assertFalse(any(op == "chat.postMessage" for op, _ in self.web.calls))

    def exchange(self):
        return slack_gate.Exchange(
            self.store, self.instance, lambda: None, real=False, elapsed=lambda: self.now
        )

    def issue(self, *, first=True):
        ex = self.exchange()
        ex.extra(uuid4(), self.reader, initiative=first)
        return ex

    def post(self, ex, body):
        return ex.submit(dict(instance=ex.grant["instance"], incoming=None, out=uuid4(), body=body))

    def test_abandoned_preparation_does_not_spend_spacing(self):
        self.issue()
        self.assertFalse(self.mark.exists())
        self.now += 226
        next_group = self.issue()
        self.now += 11
        self.assertEqual(self.post(next_group, "The tide has changed."), "simulated")
        started = self.now
        self.assertEqual(self.store.read(self.mark)["at"], started)
        self.now += 5
        self.assertEqual(self.post(self.issue(first=False), "The current turned."), "simulated")
        self.assertEqual(self.store.read(self.mark)["at"], started)
        self.now = started + 299
        with self.assertRaisesRegex(Rejected, "cooldown"):
            self.issue()
        self.now += 1
        self.assertEqual(self.post(self.issue(), "One more note."), "simulated")

    def test_two_issued_tickets_recheck_spacing_under_store_lock(self):
        first, second = self.issue(), self.issue()
        self.assertEqual(self.post(first, "Message one."), "simulated")
        self.now += 6
        self.assertEqual(self.post(second, "Message two."), "skipped")
        with self.assertRaisesRegex(Rejected, "already_reserved"):
            self.post(second, "Message two.")
        self.assertEqual(len(list(self.store.root.glob("reserved-*"))), 1)

    def test_expired_ticket_never_starts_spacing(self):
        ex = self.issue()
        self.now += 241
        self.assertEqual(self.post(ex, "Outdated."), "skipped")
        self.assertFalse(self.mark.exists())
        self.assertEqual(self.post(self.issue(), "Current."), "simulated")
