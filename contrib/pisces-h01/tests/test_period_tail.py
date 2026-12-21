"""Explicit recovery of one released writer. No synthetic dispatch or Slack."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_period_cadence as fixture

from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import UNLIMITED
from sandbox import period_cadence as cadence
from sandbox import period_late as late
from sandbox import period_span as span
from sandbox import period_tail as tail


class Tail(unittest.TestCase):
    def setUp(self):
        self.old = uuid4()
        self.tickets = [
            [uuid4(), i + 1, hashed(i), hashed(i + 1), i < 82 or i >= 84]
            for i in range(86)
        ]
        self.confirmed = {uuid4(): [uuid4(), uuid4(), i] for i in (3, 4)}
        self.body = {"generation": 70, "tickets": self.tickets}
        self.clock = SimpleNamespace(
            ref="last",
            data={
                "state": "released",
                "started": 9,
                "ended": 9,
                "epoch": 12,
                "subject": "busy",
            },
        )
        self.v = SimpleNamespace(
            grant=self.old,
            epoch=12,
            frontier="last",
            order=["last"],
            get=lambda *a, **k: self.clock,
            events={"last": {"kind": "runtime.clock", "grant": self.old}},
            checksum=lambda: hashed("history"),
        )
        self.units = [
            {
                "request": t[0],
                "state": "completed",
                "accounting": "known",
                "thread": "busy",
                "segment": "last",
                "provider": "codex",
                "role": "recap",
            }
            for t in self.tickets
        ]
        self.services = [
            {
                "role": "monolith",
                "thread": "busy",
                "state": "closed",
                "reason": "revoked",
                "segment": "last",
                "units": [self.tickets[-1][0]],
                "jobs": [],
                "errors": ["partial_log"],
            }
        ]
        self.stage = {"prefix": hashed("prefix")}
        self.actions = [{"request": self.tickets[0][0]}]
        self.enterContext(
            patch.object(tail, "RECEIPTS", hashed([self.tickets, self.confirmed]))
        )
        self.enterContext(
            patch.object(
                tail,
                "BOUNDARY",
                tail.anchor(
                    70,
                    self.v,
                    self.stage["prefix"],
                    self.tickets,
                    hashed(dict.fromkeys(self.confirmed, "sent")),
                ),
            )
        )

    def released(self):
        return tail.released(
            self.v,
            self.stage,
            self.body,
            self.units,
            self.services,
            self.actions,
            self.confirmed,
        )

    def test_only_the_reviewed_closed_recap(self):
        self.assertEqual(self.released(), 9)
        for row, changes in [
            (self.body, {"generation": 71}),
            (self.stage, {"prefix": hashed("other")}),
            (
                self.clock.data,
                {
                    "state": "admitted",
                    "started": 10,
                    "ended": 8,
                    "epoch": 13,
                    "subject": "other",
                },
            ),
            (
                self.services[0],
                {
                    "role": "responder",
                    "state": "active",
                    "reason": "failed",
                    "jobs": ["any"],
                    "thread": "another",
                    "units": [],
                    "errors": ["another"],
                },
            ),
            (
                self.units[-1],
                {
                    "provider": "deepseek",
                    "role": "notes",
                    "state": "unknown",
                    "accounting": "reserved",
                },
            ),
            (self.v.events["last"], {"kind": "runtime.closed"}),
        ]:
            for k, new in changes.items():
                with (
                    self.subTest(k=k, new=new),
                    patch.dict(row, {k: new}),
                    self.assertRaises(Rejected),
                ):
                    self.released()
        self.actions.append({"request": self.units[-1]["request"]})
        with self.assertRaisesRegex(Rejected, "recap_terminal"):
            self.released()

    def test_missing_or_changed_receipts_never_admit(self):
        with patch.dict(self.confirmed, {}, clear=True), self.assertRaises(Rejected):
            self.released()
        with (
            patch.object(self.v, "checksum", return_value=hashed("other")),
            self.assertRaises(Rejected),
        ):
            self.released()
        self.tickets[0][3] = hashed("bad")
        with self.assertRaisesRegex(Rejected, "recap_boundary"):
            self.released()

    def test_outer_checks_all_artifacts_and_authority(self):
        info = {"previous": 69, "carry": {"authority": tail.PARENT}}
        grant = SimpleNamespace(
            purpose="private",
            managed_image=True,
            paired_dm=True,
            web_reads=0,
            rest_ms=0,
            initiative_limit=UNLIMITED,
        )
        authority = {"terms": hashed("test")}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            p = path / "receipt-086"
            row = {"count": 1}
            p.write_text(canonical(row))
            p.chmod(0o600)
            with (
                patch.object(tail, "AUTH", hashed([info, authority])),
                patch.object(tail, "FILES", hashed([[p.name, hashed(row)]])),
            ):
                tail.outer(path, info, authority, grant)
                for k, val in (
                    ("purpose", "synthetic"),
                    ("rest_ms", 300000),
                    ("paired_dm", False),
                    ("web_reads", 1),
                ):
                    with (
                        self.subTest(key=k),
                        patch.object(grant, k, val),
                        self.assertRaises(Rejected),
                    ):
                        tail.outer(path, info, authority, grant)
                with self.assertRaisesRegex(Rejected, "recap_scope"):
                    tail.outer(path, dict(info, previous=70), authority, grant)
                p.write_text(canonical({"count": 2}))
                with self.assertRaisesRegex(Rejected, "recap_outer"):
                    tail.outer(path, info, authority, grant)

    def test_archival_record_is_never_a_clean_drain(self):
        mark = {
            "prior_phase": tail.PHASE,
            "boundary": tail.BOUNDARY,
            "proof": tail.RECEIPTS,
            "action": None,
            "attempted": 9,
        }
        stamp = {"generation": 70, "prior_phase": tail.PHASE, "reserved": 86}
        frame = {"report": {"used": 86}, "mail": {"sent": 2}}
        tail.archived(mark, self.tickets, stamp, frame)
        for k, v in {
            "prior_phase": "ownership_loss",
            "boundary": hashed("changed"),
            "proof": hashed("changed"),
            "attempted": 10,
            "action": hashed("action"),
        }.items():
            with self.subTest(key=k), self.assertRaises(Rejected):
                tail.archived(dict(mark, **{k: v}), self.tickets, stamp, frame)


class Handoff(unittest.TestCase):
    def setUp(self):
        sc = self.sc = fixture.Authorize()
        sc.setUp()
        self.addCleanup(sc.doCleanups)
        c = self.c = sc.c
        parent = self.parent = c.obj
        self.enterContext(patch.object(tail, "PARENT", hashed(parent)))
        prior = cadence.authorize(parent, sc.fx.case.grant(sc.paid))
        c.template = (
            prior,
            {
                "carry": dict(
                    c.template[1]["carry"], span=parent["id"], authority=hashed(parent)
                )
            },
        )
        c.report.update(last_grant=prior.id, generation=70, epoch=27)
        paid = self.paid = replace(sc.paid, flash=17674090, terra=2904315)
        c.book = replace(
            c.book,
            prior=parent,
            end=late.PHASE,
            checkpoints={parent["funding"]["anchor"]: paid, prior.id: span.Meter()},
        )
        c.obj = dict(
            parent,
            allow=tail.ALLOW,
            generation=70,
            id=uuid4(),
            previous=prior.id,
            predecessor_span=parent["id"],
            **paid.terms(unlimited=True),
        )

    def test_explicit_same_budget_same_pair_no_gap(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertLessEqual(len(canonical(c.obj).encode()), 2048)
        self.assertEqual(cadence.authorize(c.obj, c.template[0]).rest_ms, 0)

    def test_readout_checks_interrupted_parent_once_then_clean_blocks(self):
        from monitor import readout
        from sandbox import managed_period as owner

        c = self.c
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        previous = root / ("span-" + self.parent["id"])
        previous.mkdir(mode=0o700)
        owner.save(
            previous, "authority", {"terms": self.parent, "stamp": hashed(self.parent)}
        )
        auth = {"terms": c.obj, "started": c.now}
        older = c.template[1]
        grant = cadence.authorize(c.obj, self.sc.fx.case.grant(self.paid))
        first = {
            "reason": late.PHASE,
            "ok": False,
            "recovered": True,
            "prior_phase": tail.PHASE,
        }
        for i, seal in enumerate((first, {"reason": "rounds", "ok": True}), 1):
            info = {
                "start": c.now + i,
                "carry": dict(
                    older["carry"],
                    span=c.obj["id"],
                    authority=hashed(c.obj),
                    inbox_start=c.now,
                    block=i,
                ),
            }
            args = root / "child", auth, info, grant, older
            self.assertFalse(readout.funded_boundary(*args, seal))
            with self.assertRaises(Rejected):
                readout.funded_boundary(
                    *args, dict(first, prior_phase="ownership_loss")
                )
            with self.assertRaises(Rejected):
                readout.funded_boundary(*args, dict(seal, ok=not seal["ok"]))
            older = info

    def test_not_transferable_to_other_authorities_or_histories(self):
        c = self.c
        for reason in (
            "drain",
            "operator_stop",
            "segment_failed",
            "budget",
            "rounds",
            "reconciliation_required",
        ):
            with (
                self.subTest(end=reason),
                patch.object(c, "book", replace(c.book, end=reason)),
                self.assertRaises(Rejected),
            ):
                c.bind()
        for k, v in {
            "generation": 71,
            "previous": uuid4(),
            "allow": cadence.ALLOW,
            "pair": hashed("other"),
            "study": uuid4(),
            "terra_spent": self.paid.terra - 1,
            "paid_micro_cny": 0,
            "initiatives": 1,
            "until": c.obj["until"] + 1,
            "agency": True,
        }.items():
            with (
                self.subTest(k=k),
                patch.dict(c.obj, {k: v}),
                self.assertRaises(Rejected),
            ):
                c.bind()
        with patch.object(tail, "PARENT", hashed("other")), self.assertRaises(Rejected):
            c.bind()
