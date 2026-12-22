"""A paired no-count grant preserves clocks, funds, version checks and deduplication."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

import test_period_epoch as fixture
from pisces_h01.codec import Rejected, hashed, key
from pisces_h01.continuity.communication import offer, literal
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import FLASH_LONG, Grant, UNLIMITED
from sandbox import period_epoch as epoch, period_mail, period_span as span, slack_gate
from test_managed_native import bash


class PairedSharing(unittest.TestCase):
    def setUp(self):
        case = self.c = fixture.Epoch()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.old = replace(case.template[0], initiative_limit=1, reply_parts=3)
        self.paid = span.Meter(terra=1200, flash=921, groups=3, submitted=4, rounds=2)

    def grant(self, paid=None, *, agency=None):
        return span.next_grant(
            self.old,
            paid or self.paid,
            uuid4(),
            self.c.now,
            self.c.now + 10800,
            self.c.c.c,
            live=False,
            output=FLASH_LONG,
            target=524288,
            owl=epoch.OWL,
            agency=agency,
            unlimited=True,
        )

    def test_only_new_explicit_paired_terms_may_select_the_limit(self):
        c = self.c
        terms = dict(c.obj, owl=epoch.OWL, initiatives=UNLIMITED)
        with self.assertRaises(Rejected):
            c.bind(initiatives=UNLIMITED)
        for value in (None, True, "none", -1, "0", "3", "UNLIMITED"):
            with self.subTest(limit=value), self.assertRaises(Rejected):
                c.bind(owl=epoch.OWL, initiatives=value)
        for agency in ({}, {"agency": epoch.UNIFIED}):
            with self.subTest(agency=agency):
                obj = dict(terms, **agency)
                stamp, zero, _ = c.bind(owl=epoch.OWL, initiatives=UNLIMITED, **agency)
                self.assertEqual(stamp, hashed(obj))
                self.assertEqual(zero, span.Meter())
                self.assertTrue(epoch.metered(obj, zero))
                self.assertFalse(epoch.metered(obj, self.paid))
                self.assertFalse(epoch.metered(dict(obj, terra_spent=False), zero))
                carry = dict(owl=epoch.OWL, **agency)
                grant = self.grant(zero, **agency)
                epoch.check_agency(obj, carry, grant)
                limited = dict(obj, initiatives=3)
                follow = dict(obj, schema=epoch.CONTINUE, allow=epoch.FOLLOW)
                self.assertTrue(epoch.same_scope(follow, obj))
                self.assertFalse(epoch.same_scope(follow, limited))
                self.assertFalse(epoch.same_scope(dict(follow, initiatives=3), obj))
                with self.assertRaises(Rejected):
                    epoch.check_agency(limited, carry, grant)
                with self.assertRaises(Rejected):
                    epoch.check_agency(obj, carry, replace(grant, initiative_limit=3))
                with self.assertRaises(Rejected):
                    epoch.check_agency(obj, {}, grant)
                with self.assertRaises(Rejected):
                    c.bind(
                        owl=epoch.OWL, initiatives=UNLIMITED, terra_spent=1, **agency
                    )

    def test_unlimited_sharing_still_waits_for_current_reply(self):
        g = self.grant(agency=epoch.UNIFIED)
        inv = Box(role="monolith", thread=uuid4())
        reply = Box(data=dict(state="composing", epoch=1, grant=g.id))
        journal = Box(
            grant=g.id,
            epoch=1,
            get=lambda *args: None,
            items=lambda k: {"active": reply} if k == "reply" else {},
        )
        self.assertIsNone(offer(g, journal, inv, 50, 24, tools=True))
        reply.data["state"] = "delivered"
        self.assertEqual(
            offer(g, journal, inv, 50, 24, tools=True)["operation"], "share"
        )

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
