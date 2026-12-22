"""Synthetic receipt, frontier and accounting tests for the one reviewed inbox stop."""

import asyncio
import unittest
from dataclasses import replace
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

import test_period_delivery as previous
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import MIXED
from sandbox import period_delivery, period_pair, period_revision as policy
from sandbox import period_span as span, period_terminal as terminal


class PendingTicket(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ident, grant, thread, request = (uuid4() for _ in range(4))
        x = self.x = dict(
            id=ident,
            ticket=dict(instance=ident),
            state="dropped",
            lease=None,
            reason="grant_ended_before_composition",
            received=policy.RECEIVED_MS,
            version=24,
            epoch=66,
            grant=grant,
            thread=thread,
            incoming=uuid4(),
        )
        receipt = dict(request=request, grant=grant)
        unit = dict(
            epoch=66,
            grant=grant,
            request=request,
            receipt=receipt,
            role="monolith",
            accounting="known",
            state="completed",
        )
        self.proof = dict(
            schema=policy.PROOF,
            incoming=ident,
            ticket=hashed(x),
            epoch=66,
            grant=grant,
            request=request,
            receipt=hashed(receipt),
            evidence=policy.EVIDENCE,
        )
        self.row = Box(data=x, version=2, ref=uuid4())
        self.unit = Box(data=unit, ref=uuid4())
        rows = {("unit", request): self.unit, ("reply", ident): self.row}
        j = Box(
            clock=Mock(return_value=x["received"] + 1200000),
            emit=Mock(),
            epoch=67,
            grant=uuid4(),
            get=lambda k, i, required: rows[k, i],
        )
        g = Box(
            inbox=Box(deps=Box(valid=Mock(return_value=True))),
            cfg=Box(unified_agency=False),
            grant=Box(managed_image=True, policy_version=MIXED, event_dm=False),
        )
        self.dm = Box(
            error=None,
            pending_dm=False,
            real=True,
            thread=thread,
            j=j,
            g=g,
            unanswered=ident,
            crossed=self.proof,
            queued=asyncio.Event(),
            ready=Mock(return_value=[]),
        )

    async def test_event_inbox_never_reauthorizes_a_reply(self):
        self.dm.g.grant.event_dm=True
        with self.assertRaisesRegex(Rejected,"event_dm_scope"):
            await Paired.reauthorize(self.dm)
        self.dm.j.emit.assert_not_called()
        self.assertFalse(self.dm.queued.is_set())

    async def test_unified_agency_cannot_enter_legacy_reply_catchup(self):
        self.dm.g.cfg.unified_agency = True
        with self.assertRaisesRegex(Rejected, "legacy_reply_catchup"):
            await Paired.reauthorize(self.dm)
        self.dm.j.emit.assert_not_called()

    async def test_one_new_claim_only_for_the_same_latest_ticket(self):
        d = self.dm
        await Paired.reauthorize(d)
        d.j.emit.assert_called_once()
        name, changes, refs, facts = d.j.emit.call_args.args
        self.assertEqual(
            (name, facts["reason"]), ("reply.queued", "verified_not_submitted")
        )
        self.assertEqual(refs, [self.row.ref, self.unit.ref])
        job = changes[0]["data"]
        self.assertEqual(job["prior_job"], self.row.ref)
        self.assertEqual(
            (job["grant"], job["epoch"], job["lease"]), (d.j.grant, 67, None)
        )
        self.assertEqual(job["state"], "queued")
        self.assertTrue(d.queued.is_set())
        self.assertIsNone(d.unanswered)
        self.assertIsNone(d.crossed)
        self.assertEqual(self.x["state"], "dropped")

    async def test_edits_deletion_newer_message_and_expiry_supersede(self):
        d = self.dm
        for valid, busy, age in (
            (False, False, 1),
            (True, True, 1),
            (True, False, 10800000),
            (True, False, -1),
        ):
            d.unanswered, d.crossed = self.x["id"], self.proof
            d.g.inbox.deps.valid.return_value = valid
            d.ready.return_value = busy
            d.j.clock.return_value = self.x["received"] + age
            await Paired.reauthorize(d)
            d.j.emit.assert_not_called()

    async def test_no_replay_even_with_a_different_ticket_digest(self):
        for k, v in dict(
            lease=uuid4(),
            unit=uuid4(),
            prior_job=uuid4(),
            claimed=1,
            out=uuid4(),
            reason="other",
            state="sent",
            version=25,
            received=0,
            epoch=65,
        ).items():
            with (
                self.subTest(field=k),
                patch.dict(self.x, {k: v}),
                self.assertRaises(Rejected),
            ):
                self.dm.unanswered = self.x["id"]
                self.dm.crossed = dict(self.proof, ticket=hashed(self.x))
                await Paired.reauthorize(self.dm)
        self.dm.j.emit.assert_not_called()

    def test_seal_binds_all_results_and_single_ticket(self):
        services = [{}, dict(errors=["pending_revision"])]
        units = [
            dict(provider="deepseek", state="completed", accounting="known")
            for _ in range(34)
        ]
        units[12]["state"] = "rejected"
        actions = [dict(state="finished", rc=0, result=hashed(i)) for i in range(34)]
        parts = [dict(state="sent", purpose="share")]
        args = [
            services,
            units,
            actions,
            parts,
            [self.x],
            [hashed(i) for i in range(34)],
        ]
        with (
            patch.object(policy, "EVIDENCE", hashed(args)),
            patch.object(policy.period_timeout, "earlier_empty", return_value=True),
        ):
            self.assertTrue(policy.review(*args))
            for target, key, value in [
                (actions[6], "result", hashed(-1)),
                (parts[0], "state", "unknown"),
                (units[-1], "accounting", "unknown"),
                (self.x, "lease", uuid4()),
            ]:
                with patch.dict(target, {key: value}):
                    self.assertFalse(policy.review(*args))


class OneAdmission(unittest.TestCase):
    def test_same_pair_budget_end_and_unique_successor(self):
        fixture = previous.Continuation()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        c = fixture.c
        parent = c.obj
        c.now += 500
        self.enterContext(patch.object(policy, "EARLIEST", c.now - 300))
        self.enterContext(patch.object(policy, "RECEIVED_MS", (c.now - 600) * 1000))
        self.enterContext(patch.object(policy, "UNTIL", parent["until"]))
        prior = replace(
            c.template[0],
            id=uuid4(),
            terra_spent=973315,
            flash_paid_micro=9369016,
            initiative_limit=2,
        )
        carry = dict(
            c.template[1]["carry"], span=parent["id"], authority=hashed(parent)
        )
        c.template = prior, {"carry": carry}
        paid = replace(fixture.paid, flash=10473860, groups=2)
        c.book = replace(
            c.book,
            prior=parent,
            checkpoints={parent["funding"]["anchor"]: paid, prior.id: span.Meter()},
        )
        proof = dict(
            fixture.proof,
            grant=prior.id,
            epoch=41,
            schema=policy.PROOF,
            evidence=policy.EVIDENCE,
            incoming=uuid4(),
            ticket=hashed(uuid4()),
        )
        c.report.update(
            last_grant=prior.id, generation=66, epoch=41, terminal_review=proof
        )
        self.enterContext(
            patch.object(
                policy,
                "PARENT",
                hashed(
                    [
                        "revision/1",
                        66,
                        proof["state"],
                        prior.id,
                        hashed(parent),
                        proof["receipt"],
                    ]
                ),
            )
        )
        c.obj = dict(
            parent,
            schema=policy.SCHEMA,
            allow=policy.ALLOW,
            previous=prior.id,
            generation=66,
            predecessor_span=parent["id"],
            id=uuid4(),
            reviewed=hashed(proof),
            material=period_pair.ORIGINAL,
            **paid.terms(),
        )
        self.assertEqual(c.bind(), (hashed(c.obj), paid, c.book.inbox))
        self.assertEqual(c.obj["initiatives"], 1)
        self.assertFalse(
            terminal.matches(c.obj, dict(proof, schema=period_delivery.PROOF))
        )
        self.assertFalse(policy.window(c.obj, policy.RECEIVED_MS // 1000 + 10800))
        for k, v in dict(
            initiatives=2,
            previous=uuid4(),
            pair=hashed(uuid4()),
            paid_micro_cny=9369016,
            generation=65,
            until=parent["until"] + 1,
            material=period_pair.DISPLAY,
            target=hashed(uuid4()),
            terra_spent=0,
            id=parent["id"],
            reviewed=hashed("other"),
        ).items():
            with self.subTest(field=k), self.assertRaises(Rejected):
                c.bind(**{k: v})
