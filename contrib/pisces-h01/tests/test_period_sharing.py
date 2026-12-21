"""A paired no-count grant preserves clocks, funds, version checks and deduplication."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

import test_period_delivery as fixture
from monitor import readout
from pisces_h01.codec import Rejected, canonical, hashed, key
from pisces_h01.continuity.communication import offer, literal
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant, UNLIMITED
from sandbox import (
    managed_period as owner,
    period_epoch as epoch,
    period_mail,
    period_pair,
    period_revision as revision,
)
from sandbox import period_sharing as sharing, period_span as span, slack_gate
from test_managed_native import bash


class PairedSharing(unittest.TestCase):
    def setUp(self):
        fx = fixture.Continuation()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.c = c = fx.c
        c.now += 750
        self.old = old = replace(
            c.template[0],
            id=uuid4(),
            terra_spent=973315,
            flash_paid_micro=10473860,
            initiative_limit=1,
        )
        parent = self.parent = dict(
            c.obj,
            schema=revision.SCHEMA,
            allow=revision.ALLOW,
            material=period_pair.ORIGINAL,
            initiatives=1,
            paid_micro_cny=10473860,
            generation=66,
            id=uuid4(),
        )
        self.enterContext(patch.object(sharing, "EARLIEST", c.now - 100))
        self.enterContext(patch.object(sharing, "UNTIL", parent["until"]))
        self.enterContext(patch.object(sharing, "PARENT", hashed(parent)))
        carry = dict(
            c.template[1]["carry"],
            authority=hashed(parent),
            span=parent["id"],
            material=period_pair.ORIGINAL,
        )
        c.template = (old, dict(carry=carry))
        c.report.pop("terminal_review")
        c.report.update(last_grant=old.id, generation=67, epoch=42)
        self.paid = paid = replace(fx.paid, terra=1008514, flash=10800000, groups=3)
        c.book = replace(
            c.book,
            prior=parent,
            end="drain",
            checkpoints={parent["funding"]["anchor"]: paid, old.id: span.Meter()},
        )
        c.obj = dict(
            parent,
            id=uuid4(),
            predecessor_span=parent["id"],
            previous=old.id,
            generation=67,
            schema=sharing.SCHEMA,
            allow=sharing.ALLOW,
            **paid.terms(unlimited=True),
        )
        c.obj.pop("reviewed")

    def grant(self, paid=None):
        return span.next_grant(
            self.old,
            paid or self.paid,
            uuid4(),
            self.c.now,
            self.c.now + 10800,
            self.c.c.c,
            live=False,
            output=50000,
            target=524288,
            owl=epoch.OWL,
            terra_target_tokens=400000,
            unlimited=True,
        )

    def test_clean_handoff_only_with_identical_funding_pair_scope_and_expiry(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertLessEqual(len(canonical(c.obj).encode()), 2048)
        self.assertTrue(epoch.valid_clock(c.obj, c.now))
        self.assertFalse(epoch.valid_clock(c.obj, c.obj["until"]))
        self.assertFalse(epoch.valid_clock(c.obj, sharing.EARLIEST - 1))
        for k, v in dict(
            schema=epoch.CONTINUE,
            allow=epoch.FOLLOW,
            previous=uuid4(),
            initiatives=None,
            reviewed=hashed("other"),
            study=uuid4(),
            target=hashed("new"),
            pair=hashed("new"),
            material=period_pair.DISPLAY,
            until=c.obj["until"] + 1,
            paid_micro_cny=0,
            terra_spent=0,
            reading=hashed("changed"),
            generation=68,
        ).items():
            with self.subTest(field=k), self.assertRaises(Rejected):
                c.bind(**{k: v})
        for end in (
            "segment_failed",
            "budget",
            "rounds",
            "operator_stop",
            "time_margin",
        ):
            with (
                self.subTest(end=end),
                patch.object(c, "book", replace(c.book, end=end)),
                self.assertRaises(Rejected),
            ):
                c.bind()
        with (
            patch.object(sharing, "PARENT", hashed("unrelated")),
            self.assertRaises(Rejected),
        ):
            c.bind()

    def test_readout_checks_drained_parent_and_inherited_clock_across_blocks(self):
        c = self.c
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        parent = root / ("span-" + self.parent["id"])
        parent.mkdir(mode=0o700)
        owner.save(
            parent, "authority", dict(terms=self.parent, stamp=hashed(self.parent))
        )
        auth = dict(terms=c.obj, started=c.now)
        older = c.template[1]
        g = self.grant()
        self.enterContext(patch.object(revision, "EARLIEST", c.now - 1))
        self.enterContext(patch.object(revision, "UNTIL", c.obj["until"]))
        self.enterContext(patch.object(revision, "INBOX", c.now - 1))
        for index, start in enumerate(range(c.now, c.obj["until"], 10800), 1):
            carry = dict(
                older["carry"],
                span=c.obj["id"],
                authority=hashed(c.obj),
                inbox_start=sharing.inbox_start(c.now, start),
                block=index,
            )
            info = dict(start=start, carry=carry)
            seal = dict(reason="drain" if index == 1 else "rounds", ok=True)
            args = (root / "child", auth, info, g, older, seal)
            self.assertFalse(readout.funded_boundary(*args))
            if index == 1:
                with patch.dict(seal, reason="rounds"), self.assertRaises(Rejected):
                    readout.funded_boundary(*args)
            with patch.dict(auth, terminal={}), self.assertRaises(Rejected):
                readout.funded_boundary(*args)
            with patch.dict(carry, inbox_start=start + 1), self.assertRaises(Rejected):
                readout.funded_boundary(*args)
            older = info

    def test_explicit_flag_survives_serialization_and_not_a_numeric_sentinel(self):
        g = self.grant()
        self.assertEqual(Grant.load(json.loads(json.dumps(asdict(g)))), g)
        self.assertTrue(g.permits_initiative(10**9))
        self.assertNotEqual(g.fingerprint, replace(g, initiative_limit=1).fingerprint)
        for v in (None, False, -1, 4, 99999, "infinite", "3"):
            with self.subTest(v=v), self.assertRaises(Rejected):
                replace(g, initiative_limit=v)
        for changes in (
            dict(paired_dm=False),
            dict(mode="off"),
            dict(terra_spent=None),
            dict(scheduling=replace(g.scheduling, image_cognition=False)),
        ):
            with self.assertRaises(Rejected):
                replace(g, **changes)
        self.assertTrue(self.old.permits_initiative(0))
        self.assertFalse(self.old.permits_initiative(1))
        self.assertFalse(replace(g, initiative_limit=0).permits_initiative(0))
        self.assertEqual(self.grant().reply_parts, self.old.reply_parts)

    def test_fourth_and_later_shares_cross_accounting_blocks_without_refreshing_money(
        self,
    ):
        unit = dict(
            resolved=True,
            withdrawn=False,
            provider="deepseek",
            sample=dict(in_tok=120, out_tok=19),
            charge=340,
            held=900,
        )
        next_total = self.paid.add([unit] * 8, 8, 2, 0, unlimited=True)
        self.assertEqual(
            (next_total.groups, next_total.flash), (11, self.paid.flash + 8 * 340)
        )
        g = self.grant(next_total)
        self.assertEqual(g.initiative_limit, UNLIMITED)
        self.assertEqual(g.flash_paid_micro, next_total.flash)
        self.assertEqual(g.terra_spent, self.paid.terra)
        with self.assertRaises(Rejected):
            self.paid.add([unit] * 3, 4, 1, 0, unlimited=True)
        with self.assertRaises(Rejected):
            self.paid.add([unit] * 8, 8, 2, 0)
        with self.assertRaises(Rejected):
            self.grant(replace(next_total, flash=50000000))
        with self.assertRaises(Rejected):
            self.grant(replace(next_total, terra=100000000))

    def test_same_group_and_stale_or_unconfirmed_requests_never_reissued(self):
        g = self.grant()
        ident = uuid4()
        inv = Box(role="monolith", thread=ident)
        history = {}
        j = Box(grant=g.id, items=lambda k: history, get=lambda *args: None)
        mail = object.__new__(period_mail.Mailbox)
        mail.g, mail.a, mail.epoch, mail.version = g, Box(controls=Mock()), 43, 24
        mail.initiatives, mail.status, mail.products, mail.leases = set(), {}, {}, {}
        mail.store, mail.instance, mail.real, mail.writer = (
            None,
            uuid4(),
            False,
            slack_gate.Inbox(),
        )
        mail.permitted = Mock()
        mail.fault, mail.ack, mail.polls = False, None, 1
        with patch.object(
            slack_gate.Exchange, "extra", return_value={"test": True}
        ) as transport:
            for i in range(7):
                permission = offer(g, j, inv, 50, 24, tools=True)
                self.assertEqual(permission["operation"], "share")
                request = uuid4()
                group = key("outbound", g.id, request, "share")
                digest = hashed("A new message.")
                product = bash(
                    literal("share", "A new message.\n[[next]]\nA second line.")
                )
                packet = Box(
                    envelope=dict(request=request, thread=ident, role="monolith"),
                    manifest=dict(communication=permission, unshown_relevant=False),
                )
                mail.authorize(
                    packet, Box(state="completed", response=product, tools=())
                )
                item = dict(
                    id=key("slack.part", group, 1),
                    group=group,
                    index=1,
                    epoch=43,
                    version=24,
                    thread=ident,
                    purpose="share",
                    request=request,
                    grant=g.id,
                    total=2,
                    digest=digest,
                )
                with self.assertRaises(Rejected):
                    mail.extra(dict(item, version=23))
                mail.extra(item)
                history[i] = Box(data=item)
                with self.assertRaises(Rejected):
                    mail.extra(item)
                second = dict(
                    item,
                    id=key("slack.part", group, 2),
                    index=2,
                    digest=hashed("A second line."),
                )
                with self.assertRaises(Rejected):
                    mail.extra(second)
                mail.status[item["id"]] = "simulated"
                mail.extra(second)
            self.assertEqual((len(mail.initiatives), transport.call_count), (7, 14))
            self.assertIsNone(
                offer(replace(g, initiative_limit=3), j, inv, 50, 24, tools=True)
            )
            self.assertEqual(
                [call.kwargs["initiative"] for call in transport.call_args_list],
                [True, False] * 7,
            )


class TimeBounds(unittest.TestCase):
    def test_inherited_inbox_uses_real_clock_across_all_blocks(self):
        for start in range(sharing.EARLIEST, sharing.UNTIL, 10800):
            floor = sharing.inbox_start(sharing.EARLIEST, start)
            self.assertGreaterEqual(floor, sharing.INBOX)
            self.assertLessEqual(
                min(start + 10800, sharing.UNTIL) - floor, span.MAXIMUM
            )
        with self.assertRaises(Rejected):
            sharing.inbox_start(sharing.EARLIEST, sharing.UNTIL)

    def test_five_minute_spacing_stays_in_shared_store(self):
        self.assertEqual(slack_gate.REPEAT, 300)
        with tempfile.TemporaryDirectory() as folder:
            store = Box(
                root=Path(folder),
                clock=Mock(return_value=1000),
                read=lambda f: json.loads(f.read_text()),
            )

            def issue():
                slack_gate.Exchange(store, uuid4(), lambda: None, real=False).rate(
                    "initiative", slack_gate.REPEAT
                )

            issue()
            store.clock.return_value = 1299
            with self.assertRaisesRegex(Rejected, "cooldown"):
                issue()
            store.clock.return_value = 1300
            issue()
