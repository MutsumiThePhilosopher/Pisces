"""Public reading requires a separately verified handoff. No operator secrets or network."""

import json
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import test_period_tail as fixture

from monitor import readout
from pisces_h01 import limits
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant
from sandbox import managed_period as owner
from sandbox import period_cadence as cadence
from sandbox import period_span as span


class PublicBoundary(unittest.TestCase):
    def setUp(self):
        self.parent_case = case = fixture.Handoff()
        case.setUp()
        self.addCleanup(case.doCleanups)
        c = self.c = case.c
        self.parent = parent = c.obj
        self.enterContext(patch.object(cadence, "READ_PARENT", hashed(parent)))
        prior = self.prior = cadence.authorize(parent, case.sc.fx.case.grant(case.paid))
        c.template = (
            prior,
            {
                "carry": dict(
                    c.template[1]["carry"],
                    span=parent["id"],
                    authority=hashed(parent),
                    reading=parent["reading"],
                )
            },
        )
        c.report.update(last_grant=prior.id, generation=71, epoch=28)
        paid = self.paid = replace(case.paid, flash=18248012, terra=2960615)
        c.book = replace(
            c.book,
            prior=parent,
            end="drain",
            checkpoints={parent["funding"]["anchor"]: paid, prior.id: span.Meter()},
        )
        c.obj = dict(
            parent,
            allow=cadence.READ,
            generation=71,
            id=uuid4(),
            previous=prior.id,
            predecessor_span=parent["id"],
            **paid.terms(unlimited=True),
        )

    def grant(self):
        return cadence.authorize(
            self.c.obj, self.parent_case.sc.fx.case.grant(self.paid)
        )

    def test_closed_parent_explicit_slot_and_budget(self):
        c = self.c
        self.assertLessEqual(len(canonical(c.obj).encode()), 2048)
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        g = self.grant()
        self.assertTrue(g.managed_image)
        self.assertTrue(g.paired_dm)
        self.assertEqual(
            (g.web_reads, g.rest_ms, g.initiative_limit), ("unlimited", 0, "unlimited")
        )
        self.assertEqual(
            (g.terra_spent, g.flash_paid_micro), (self.paid.terra, self.paid.flash)
        )
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))), g)
        self.assertEqual(cadence.authorize(c.obj, g), g)
        unchanged = {
            k: v
            for k, v in asdict(g).items()
            if k not in ("web_reads", "public_policy")
        }
        self.assertEqual(
            unchanged,
            {
                k: v
                for k, v in asdict(self.parent_case.sc.fx.case.grant(self.paid)).items()
                if k not in ("web_reads", "public_policy", "id", "rest_ms", "until_ms")
            }
            | {k: getattr(g, k) for k in ("id", "rest_ms", "until_ms")},
        )

    def test_no_change_to_older_grant(self):
        old = self.prior
        self.assertEqual(old.web_reads, 0)
        self.assertNotIn("public_policy", asdict(old))
        self.assertEqual(Grant.load(json.loads(canonical(asdict(old)))), old)
        for value in (1, 2, 3, 4):
            with self.subTest(reads=value), self.assertRaises(Rejected):
                replace(old, web_reads=value)
        with self.assertRaises(Rejected):
            cadence.authorize(self.parent, self.grant())

    def test_wrong_scope_revocation_or_mismatched_grant(self):
        g = self.grant()
        for field, value in (
            ("web_reads", 0),
            ("web_reads", 1),
            ("web_reads", 5),
            ("initiative_limit", 2),
            ("rest_ms", 300000),
            ("public_policy", "other"),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(Rejected):
                replace(g, **{field: value})
        obj = json.loads(canonical(asdict(g)))
        with self.assertRaises(Rejected):
            Grant.load({k: v for k, v in obj.items() if k != "web_reads"})
        obj.pop("public_policy")
        with self.assertRaises(Rejected):
            Grant.load(obj)
        with self.assertRaises(Rejected):
            cadence.authorize(dict(self.c.obj, allow="other"), g)
        limits.PATH.touch()
        with self.assertRaises(Rejected):
            self.grant()

    def test_drain_does_not_reset_history_or_rebind_private_data(self):
        c = self.c
        old = c.obj
        for key, v in (
            ("pair", hashed("other")),
            ("reading", hashed("other")),
            ("study", uuid4()),
            ("until", old["until"] + 1),
            ("allow", cadence.ALLOW),
            ("generation", 70),
            ("previous", uuid4()),
            ("target", hashed("target")),
            ("paid_micro_cny", 0),
            ("terra_spent", 0),
            ("initiatives", 1),
            ("wide", False),
            ("guard", hashed("other")),
        ):
            c.obj = dict(old, **{key: v})
            with self.subTest(field=key), self.assertRaises(Rejected):
                c.bind()
        c.obj = old
        for end in (
            "time_margin",
            "feedback_interrupted",
            "segment_failed",
            "halt",
            "budget",
        ):
            c.book = replace(c.book, end=end)
            with self.subTest(end=end), self.assertRaises(Rejected):
                c.bind()
        c.book = replace(c.book, end="drain")
        with (
            patch.object(cadence, "READ_PARENT", hashed("other")),
            self.assertRaises(Rejected),
        ):
            c.bind()

    def test_readout_checks_grant_across_blocks(self):
        c = self.c
        root = limits.PATH.parent
        folder = root / ("span-" + self.parent["id"])
        folder.mkdir(mode=0o700)
        owner.save(
            folder, "authority", {"terms": self.parent, "stamp": hashed(self.parent)}
        )
        auth = {"terms": c.obj, "started": c.now}
        older = c.template[1]
        g = self.grant()
        for block in (1, 2):
            info = {
                "start": c.now + block,
                "carry": dict(
                    older["carry"],
                    span=c.obj["id"],
                    authority=hashed(c.obj),
                    inbox_start=c.now,
                    block=block,
                ),
            }
            seal = {"reason": "drain" if block == 1 else "rounds", "ok": True}
            args = root / "child", auth, info, g, older, seal
            self.assertFalse(readout.funded_boundary(*args))
            with self.assertRaises(Rejected):
                readout.funded_boundary(*args[:3], self.prior, *args[4:])
            older = info
