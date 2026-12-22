"""Ledger projections must stay exact without copying private historical payloads."""
from types import SimpleNamespace
import unittest

from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import Journal, Record, uuid4
from pisces_h01.continuity.ledger import Ledger, PENDING
from pisces_h01.continuity.policy import Backend, Controls, Grant


class NoCopy(dict):
    def __deepcopy__(self, memo):
        raise AssertionError("an unrelated manifest was copied")


class LedgerSnapshot(unittest.TestCase):
    def setUp(self):
        p = Backend("codex", "gpt-offline-terra", "codex_ephemeral", 6,
                    ("synthetic",), minimum_interval_ms=500)
        self.grant = Grant(uuid4(), 1900000000000, 120000, 6, "codex", (p,), mode="active")
        self.now = 1800
        self.j = Journal(SimpleNamespace(root=uuid4()), clock=lambda: self.now)
        self.ledger = Ledger(self.j, Controls(self.grant))

    def add(self, ident, current, *, state="completed", at=1000, payload=None):
        data = dict(grant=self.grant.id if current else "old", state=state,
                    provider="codex", reserved_at=at, amount=3, accounting="known",
                    manifest={} if payload is None else payload,
                    receipt=dict(usage=dict(in_tok=87, out_tok=3, cached=12)))
        self.j.records["unit", ident] = Record(1, uuid4(), ("synthetic",), data)

    def test_decisions_skip_payloads_and_rate_uses_only_the_current_grant(self):
        for i in range(500):
            self.add(str(i), False, at=9000, payload=NoCopy())
        self.j.records["action", "other"] = Record(1, uuid4(), (), NoCopy())
        self.add("new", True, at=1301, payload=NoCopy())
        self.assertEqual(self.ledger.remaining(), 5)
        self.assertEqual(self.ledger.pending(), {})
        self.assertFalse(self.ledger.rate_ready("codex"))
        with self.assertRaisesRegex(Rejected, "rate_limit"):
            self.ledger.capacity("codex")
        self.now += 1
        self.assertTrue(self.ledger.rate_ready("codex"))
        self.assertIsNone(self.ledger.capacity("codex"))
        self.assertEqual(self.ledger.report(), dict(
            grant=self.grant.id, limit=6, used=1, remaining=5, pending=[],
            providers=dict(codex=dict(limit=6, units=1, left=5, unsettled=0,
                                      known=dict(in_tok=87, out_tok=3, cached=12),
                                      billed=3, committed=None))))

    def test_old_unknowns_block_and_public_records_are_defensive_copies(self):
        self.add("settled", False, payload=NoCopy())
        self.add("new", True, payload=dict(refs=["first"]))
        for state in (*PENDING, "quarantined"):
            self.add(state, False, state=state, payload=dict(refs=["old"]))
        current = self.ledger.current()
        self.assertEqual(list(current), ["new"])
        current["new"].data["manifest"]["refs"].clear()
        pending = self.ledger.pending()
        self.assertEqual(list(pending), [*PENDING, "quarantined"])
        for item in pending.values():
            item.data["state"] = "completed"
            item.data["manifest"]["refs"].clear()
        self.assertEqual(self.ledger.report()["pending"], list(pending))
        self.assertEqual(self.ledger.pending()["unknown"].data["manifest"]["refs"], ["old"])
        self.assertEqual(self.ledger.current()["new"].data["manifest"]["refs"], ["first"])
        with self.assertRaisesRegex(Rejected, "permit_unavailable"):
            self.ledger.capacity("codex")
        for state in pending:
            self.add(state, False)
        self.assertFalse(self.ledger.pending())
        self.assertIsNone(self.ledger.capacity("codex"))
