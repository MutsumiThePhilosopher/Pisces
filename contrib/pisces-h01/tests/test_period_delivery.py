"""Only the single late confirmed share may cross this reviewed boundary."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import test_period_timeout as old

from monitor import readout
from pisces_h01.codec import Rejected, hashed, key
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as owner
from sandbox import period_delivery as delivery
from sandbox import period_epoch as epoch
from sandbox import period_span as span
from sandbox import period_terminal as terminal
from sandbox import period_timeout as timeout


class RecordedPost(unittest.TestCase):
    def setUp(self):
        f = self.f = old.Replay()
        f.setUp()
        self.addCleanup(f.doCleanups)
        s = f.service
        units, actions = [], []
        for i in range(6):
            req, call = uuid4(), uuid4()
            r = dict(f.receipt, request=req, epoch=23, grant=f.view.grant)
            u = dict(f.unit, receipt=r, request=req)
            units.append(u)
            a = dict(
                f.action,
                request=req,
                call=call,
                id=key("proposal", req, call),
                state="finished",
                rc=0,
                ended=20036,
                reason=None,
                result=hashed(i),
                effects=[],
            )
            actions.append(a)
        self.effect = {
            "operation": "slack",
            "receipt": hashed(
                {
                    "purpose": "share",
                    "parts": ["sent"],
                    "requested": 1,
                    "confirmed": 1,
                    "simulation": False,
                }
            ),
            "at": 1100,
            "committed": 20000,
        }
        a["effects"] = [self.effect]
        group = key("outbound", f.view.grant, req, "share")
        ident = key("slack.part", group, 1)
        self.attempt = {
            "key": ident,
            "request": req,
            "grant": f.view.grant,
            "index": 1,
            "purpose": "share",
            "version": 23,
            "out": uuid4(),
        }
        part = self.part = dict(
            self.attempt,
            id=ident,
            state="sent",
            thread=a["thread"],
            epoch=23,
            group=group,
            total=1,
            at=1150,
            ended=19990,
            notice=uuid4(),
        )
        part.pop("key")
        f.rows.update(unit=units, action=actions, part=[part])
        s.update(
            errors=["tool_expired"],
            jobs=[a["id"] for a in actions],
            units=[u["request"] for u in units],
        )
        self.enterContext(patch.object(delivery, "ATTEMPT", hashed(self.attempt)))

    def proof(self):
        return self.f.proof(generation=delivery.GENERATION)

    def test_only_one_late_settled_receipt(self):
        proof = self.proof()
        self.assertEqual((proof["sent"], proof["schema"]), (1, delivery.PROOF))
        self.assertIsNone(self.f.proof(generation=delivery.GENERATION + 1))
        self.assertIsNone(self.f.proof(generation=timeout.GENERATION))
        rows = self.f.rows
        for target, changes in [
            (self.f.service, {"errors": ["unverified_tool"], "code": 0, "jobs": []}),
            (
                rows["unit"][2],
                {"accounting": "unknown", "presented": False, "cancel_at": 1},
            ),
            (
                rows["unit"][3]["receipt"],
                {"calls": 0, "retries": 1, "usage": None, "remote_end": False},
            ),
            (
                rows["action"][0],
                {"pending": "x", "effects": [self.effect], "partial": True, "rc": 125},
            ),
            (
                rows["action"][-1],
                {"started": 19000, "attempts": 2, "state": "unknown", "result": None},
            ),
            (
                self.effect,
                {
                    "operation": "append",
                    "receipt": hashed("unconfirmed"),
                    "committed": 999,
                },
            ),
            (
                self.part,
                {
                    "total": 2,
                    "purpose": "answer",
                    "state": "unknown",
                    "grant": uuid4(),
                    "group": uuid4(),
                    "request": uuid4(),
                    "version": 50,
                    "out": uuid4(),
                },
            ),
            (
                rows,
                {
                    "reply": [self.part],
                    "part": [self.part, self.part],
                    "followup": [self.part],
                },
            ),
        ]:
            for k, v in changes.items():
                with self.subTest(field=k), patch.dict(target, {k: v}):
                    self.assertIsNone(self.proof())

    def test_outer_attempt_and_receipt_must_match_the_sealed_post(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        p = self.proof()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            ident = self.part["id"]
            owner.save(path, "mail-attempt-" + ident, self.attempt)
            ack = {"key": ident, "grant": self.part["grant"], "status": "delivered"}
            receipt = "mail-receipt-" + ident
            owner.save(path, receipt, ack)
            authority = hashed("grant")
            self.enterContext(
                patch.object(
                    delivery,
                    "PARENT",
                    hashed(
                        [
                            "reviewed-delivery/1",
                            65,
                            p["state"],
                            p["grant"],
                            authority,
                            p["receipt"],
                        ]
                    ),
                )
            )
            info = {
                "carry": {
                    "block": 1,
                    "inbox_start": delivery.INBOX,
                    "authority": authority,
                }
            }
            frame = {
                "grant": p["grant"],
                "actions": 6,
                "summary": {"started": 1},
                "mail": {"received": 0},
            }
            seal = {
                "generation": 65,
                "digest": p["state"],
                "reserved": 6,
                "executions": 6,
            }
            mail = {"delivered": 1, "share": 1, "reply": 0, "answer": 0}
            rows = [
                {
                    "withdrawn": False,
                    "provider": "deepseek",
                    "charge": charge,
                    "held": 500000,
                    "sample": {"role": "monolith"},
                }
                for charge in [40000] * 5 + [7833]
            ]
            args = (path, info, frame, seal, p, rows, mail)
            self.assertTrue(delivery.verify(*args))
            for target, changes in [
                (mail, {"delivered": 0, "share": 0, "reply": 1}),
                (rows[1], {"charge": 0, "withdrawn": True, "provider": "codex"}),
                (seal, {"generation": 66, "digest": hashed("other"), "executions": 5}),
                (p, {"receipt": hashed("changed"), "request": uuid4()}),
            ]:
                for k, v in changes.items():
                    with (
                        self.subTest(field=k),
                        patch.dict(target, {k: v}),
                        self.assertRaises(Rejected),
                    ):
                        delivery.verify(*args)
            (path / receipt).unlink()
            owner.save(path, receipt, dict(ack, status="unconfirmed"))
            with self.assertRaises(Rejected):
                delivery.verify(*args)


class Continuation(unittest.TestCase):
    def setUp(self):
        fixture = old.Handoff()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.c = c = fixture.c
        self.parent = parent = dict(
            c.obj, terra_spent=973315, paid_micro_cny=9161183, initiatives=3
        )
        self.enterContext(patch.object(delivery, "UNTIL", parent["until"]))
        self.enterContext(patch.object(delivery, "INBOX", c.now))
        self.enterContext(patch.object(delivery, "EARLIEST", c.now + 300))
        c.now += 500
        prior = replace(
            c.template[0],
            id=uuid4(),
            terra_spent=973315,
            flash_paid_micro=9161183,
            initiative_limit=3,
        )
        carry = dict(
            c.template[1]["carry"],
            span=parent["id"],
            authority=hashed(parent),
            until=parent["until"],
            inbox_start=delivery.INBOX,
        )
        carry.pop("study_debit", None)
        c.template = (prior, {"carry": carry})
        paid = self.paid = replace(fixture.paid, terra=973315, flash=9369016, groups=1)
        c.book = replace(
            c.book,
            prior=parent,
            checkpoints={parent["funding"]["anchor"]: paid, prior.id: span.Meter()},
        )
        proof = self.proof = dict(
            fixture.proof, grant=prior.id, sent=1, schema=delivery.PROOF, epoch=40
        )
        c.report.update(
            last_grant=prior.id, generation=65, epoch=40, terminal_review=proof
        )
        self.enterContext(
            patch.object(
                delivery,
                "PARENT",
                hashed(
                    [
                        "reviewed-delivery/1",
                        65,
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
            schema=delivery.SCHEMA,
            allow=delivery.ALLOW,
            previous=prior.id,
            generation=65,
            predecessor_span=parent["id"],
            id=uuid4(),
            reviewed=hashed(proof),
            **paid.terms(),
        )

    def test_history_distinguishes_delivery_from_staged_timeout(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            g, info = self.c.template
            owner.save(path, "sealed", {"ok": False, "generation": delivery.GENERATION})
            frame = {
                "summary": {"phase": "segment_failed"},
                "grant": g.id,
                "digest": self.proof["state"],
                "proof": [self.proof["receipt"]],
            }
            prior = ((path, dict(info, start=delivery.INBOX), g), frame)
            current = (path / "new", {}, g)
            for expected in ("late_delivery", "protected_refusal"):
                view = {"active": True, "reserved": 0, "rows": []}
                calls = [{"role": "monolith", "provider": "deepseek", "state": "completed"}]
                with (
                    patch.object(readout, "prior_periods", return_value=[prior]),
                    patch.object(readout, "call_log", side_effect=[[], calls]),
                ):
                    readout.call_view(view, current)
                self.assertNotIn("call_incomplete", view)
                self.assertEqual(view["history"][0]["calls"][0]["incident"], expected)
                frame["proof"] = [hashed("unrelated")]

    def test_no_new_funds_or_repeat_admission(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertEqual(self.paid.terms()["initiatives"], 2)
        for name, value in {
            "initiatives": 3,
            "generation": 64,
            "paid_micro_cny": 9161183,
            "terra_spent": 0,
            "until": c.obj["until"] + 1,
            "allow": timeout.ALLOW,
            "schema": timeout.SCHEMA,
            "reviewed": hashed("other"),
            "id": self.parent["id"],
            "study": uuid4(),
            "pair": hashed("other"),
            "reading": hashed("new"),
        }.items():
            with self.subTest(field=name), self.assertRaises(Rejected):
                c.bind(**{name: value})
        self.assertFalse(delivery.inherited(c.obj, self.parent, delivery.EARLIEST - 1))
        self.assertFalse(delivery.inherited(c.obj, self.parent, delivery.UNTIL))
        self.assertFalse(
            terminal.matches(c.obj, dict(self.proof, schema=timeout.PROOF))
        )
        self.assertFalse(epoch.continuation(c.obj, "drain"))
        span_case = object.__new__(span.Span)
        span_case.stamp, span_case.obj, span_case.terminal = (
            hashed(c.obj),
            c.obj,
            self.proof,
        )
        span_case.funded, span_case.prior, span_case.index = True, c.template[0], 0
        seal = {
            "generation": 65,
            "digest": self.proof["state"],
            "reason": "segment_failed",
            "ok": False,
            "stopped": True,
            "replay_matches": True,
            "automatic_resume": False,
            "pending": {},
        }
        self.assertTrue(span_case.reviewed_parent(c.report, seal))
        span_case.index = 1
        self.assertFalse(span_case.reviewed_parent(c.report, seal))
        for block in range(c.now, delivery.UNTIL, 10800):
            floor = delivery.inbox_start(c.now, block)
            self.assertGreaterEqual(floor, delivery.INBOX)
            self.assertLessEqual(
                min(block + 10800, delivery.UNTIL) - floor, span.MAXIMUM
            )
