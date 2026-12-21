"""Closed legacy timeout review, fully synthetic operator and journal fixtures."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import test_period_terminal
import test_study_refresh

from monitor import readout
from pisces_h01.codec import Rejected, canonical, hashed, key
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as owner
from sandbox import period_epoch as epoch
from sandbox import period_refresh as refresh
from sandbox import period_span as span
from sandbox import period_terminal as terminal
from sandbox import period_timeout as timeout


def commitment(generation, proof, parent):
    return hashed(
        ["reviewed-timeout/1", generation, proof["state"], proof["grant"], hashed(parent), proof["receipt"]]
    )


def protocol():
    return {"tail": "tool_calls", "counts": {"calls": 1, "content": 0, "tool": 114}}


class Replay(unittest.TestCase):
    def setUp(self):
        grant, request, thread, run, segment = [uuid4() for _ in range(5)]
        call = "job-1"
        self.receipt = {
            "request": request,
            "provider": "deepseek",
            "state": "completed",
            "calls": 1,
            "retries": 0,
            "harness_end": True,
            "remote_end": True,
            "protocol": protocol(),
            "usage": {"in_tok": 123, "out_tok": 74},
        }
        self.unit = {
            "grant": grant,
            "request": request,
            "thread": thread,
            "segment": segment,
            "role": "monolith",
            "mode": "tools",
            "provider": "deepseek",
            "epoch": 23,
            "receipt": self.receipt,
            "state": "completed",
            "accounting": "known",
            "presented": 999,
            "revision": 1,
            "fence": 1,
        }
        self.action = {
            "grant": grant,
            "epoch": 23,
            "request": request,
            "run": run,
            "thread": thread,
            "call": call,
            "role": "monolith",
            "lease": uuid4(),
            "fence": 1,
            "revision": 1,
            "started": 1000,
            "ended": 16000,
            "id": key("proposal", request, call),
            "code": hashed("script"),
            "attempts": 1,
            "state": "cancelled",
            "reason": "tool_timeout",
            "capability": "staged_local",
            "reconciliation": "effect_receipts_no_retry",
            "effects": [],
            "refusals": [],
            "rc": None,
            "result": None,
            "pending": None,
        }
        self.service = {
            "owner": 23,
            "segment": segment,
            "thread": thread,
            "run": run,
            "role": "monolith",
            "reason": "failed",
            "state": "closed",
            "code": 1,
            "errors": ["unverified_tool"],
            "jobs": [self.action["id"]],
            "units": [request],
        }
        self.rows = {"unit": [self.unit], "action": [self.action], "service": [self.service]}
        self.view = SimpleNamespace(
            grant=grant,
            epoch=23,
            items=lambda k: {n: SimpleNamespace(data=d) for n, d in enumerate(self.rows.get(k, ()))},
        )
        self.state = hashed(uuid4())

    def proof(self, **changes):
        report = {
            "generation": timeout.GENERATION,
            "ready": True,
            "continuity_digest": self.state,
            "proofs": [hashed(u["receipt"]) for u in self.rows["unit"]],
        }
        return terminal.finding(self.view, dict(report, **changes))

    def test_exactly_one_closed_job_without_an_effect(self):
        self.assertEqual(self.proof()["schema"], timeout.PROOF)
        self.assertIsNone(self.proof(generation=65))
        self.assertIsNone(self.proof(ready=False))
        self.assertIsNone(self.proof(proofs=[hashed("other")]))
        for item, cases in [
            (
                self.action,
                {
                    "effects": [{"operation": "append"}],
                    "attempts": 2,
                    "pending": {"intent": True},
                    "result": hashed("output"),
                    "timeout": {},
                    "partial": True,
                    "published": True,
                    "refusals": ["unknown"],
                    "rc": 0,
                    "reason": "unconfirmed_worker",
                    "state": "unknown",
                    "run": uuid4(),
                    "call": "different",
                    "fence": 2,
                    "started": None,
                    "ended": 998,
                },
            ),
            (self.service, {"errors": [], "code": 78, "role": "responder", "jobs": [], "state": "active"}),
            (self.unit, {"presented": None, "cancel_at": 123, "accounting": "partial", "mode": "text"}),
            (
                self.receipt,
                {"remote_end": False, "harness_end": False, "retries": 1, "usage": None, "calls": 2},
            ),
            (self.receipt["protocol"]["counts"], {"calls": 2, "content": 1, "tool": 0}),
        ]:
            for field, value in cases.items():
                old = dict(item)
                item[field] = value
                with self.subTest(field=field):
                    self.assertIsNone(self.proof())
                item.clear()
                item.update(old)
        for kind in ("part", "reply", "followup"):
            self.rows[kind] = [{"grant": self.view.grant, "state": "sent"}]
            self.assertIsNone(self.proof())
            del self.rows[kind]

    def test_only_a_metered_empty_before_the_timeout_can_be_counted(self):
        req, segment = uuid4(), uuid4()
        r = dict(
            self.receipt,
            request=req,
            state="rejected",
            reason="empty_response",
            result_hash=hashed([None, ()]),
            activity_hash=hashed("activity"),
            effort="max",
            effort_basis="request_ack",
            usage={"in_tok": 170, "out_tok": 21, "cached": 50, "uncached": 120},
            protocol={"tail": "stop", "usage_basis": "response"},
        )
        empty = dict(
            self.unit,
            request=req,
            segment=segment,
            receipt=r,
            state="rejected",
            effort="max",
            held=500,
            amount=332,
            receive=100,
        )
        first = dict(
            self.service,
            segment=segment,
            units=[req],
            jobs=[],
            code=0,
            errors=[],
            reason="proposal_rejected",
        )
        self.rows["service"].insert(0, first)
        self.rows["unit"].insert(0, empty)
        self.assertIsNotNone(self.proof())
        for obj, cases in [
            (empty, {"presented": None, "cancel_at": 10, "amount": 501, "accounting": "unknown"}),
            (first, {"code": 1, "errors": ["unverified_tool"], "reason": "yield"}),
            (
                r,
                {
                    "request": uuid4(),
                    "activity_hash": None,
                    "result_hash": hashed("unsettled"),
                    "retries": 1,
                    "reason": "transport",
                    "usage": None,
                    "remote_end": False,
                },
            ),
            (r["usage"], {"uncached": 121, "out_tok": 101}),
        ]:
            for field, value in cases.items():
                with self.subTest(field=field), patch.dict(obj, {field: value}):
                    self.assertIsNone(self.proof())
        self.assertFalse(timeout.earlier_empty(empty, [first], [{"request": req}]))

    def test_priors_must_all_be_settled_and_distinct(self):
        prior = dict(self.action, request=uuid4(), id=uuid4(), state="finished", result=hashed("ok"))
        self.rows["action"].insert(0, prior)
        self.service["jobs"].insert(0, prior["id"])
        self.assertIsNotNone(self.proof())
        for field, value in {
            "state": "cancelled",
            "pending": 1,
            "partial": True,
            "result": None,
            "request": self.unit["request"],
        }.items():
            with patch.dict(prior, {field: value}):
                self.assertIsNone(self.proof())

    def test_host_checks_the_immutable_seal_and_final_provider_receipt(self):
        fixture = test_period_terminal.Terminal()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        c = fixture.c
        path, info, frame, seal = c.args
        # Remove only the synthetic messages from this throwaway test store.
        for p in path.glob("mail-*-*"):
            p.unlink()
        r = fixture.calls[-1][1]
        r["protocol"] = protocol()
        (path / "receipt-003").write_text(canonical(r))
        frame["proof"][-1] = hashed(r)
        frame["mail"].update(attempts=0, sent=0, received=0, proof=hashed({}))
        frame.update(actions=2, confirmed_hash=hashed({}))
        seal.update(reserved=3, executions=2, mail=frame["mail"])
        proof = dict(fixture.proof, schema=timeout.PROOF, receipt=hashed(r), sent=0)
        with self.assertRaises(Rejected):
            terminal.verify(*c.args, proof)
        pin = commitment(seal["generation"], proof, c.m.obj)
        with patch.object(timeout, "GENERATION", seal["generation"]), patch.object(timeout, "PARENT", pin):
            self.assertTrue(terminal.verify(*c.args, proof))
            for field, value in {
                "digest": hashed("other"),
                "generation": 99,
                "executions": 0,
                "reserved": 4,
                "pending": {"tools": 1},
                "automatic_resume": True,
            }.items():
                with self.subTest(field=field), self.assertRaises(Rejected):
                    terminal.verify(path, info, frame, dict(seal, **{field: value}), proof)
            with self.assertRaises(Rejected):
                terminal.verify(*c.args, dict(proof, schema=terminal.PROOF))


class Handoff(unittest.TestCase):
    def setUp(self):
        fixture = test_study_refresh.Refresh()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root = fixture.root
        c = self.c = fixture.c
        self.old = old = dict(c.obj, generation=timeout.GENERATION - 1)
        self.paid = replace(fixture.paid, flash=fixture.paid.flash + 143221)
        g = span.next_grant(
            c.template[0],
            fixture.paid,
            uuid4(),
            c.now,
            c.now + 10800,
            c.c.c,
            output=50000,
            live=False,
            target=524288,
            terra_target_tokens=400000,
            owl=epoch.OWL,
        )
        carry = dict(
            c.template[1]["carry"],
            span=old["id"],
            authority=hashed(old),
            study=old["study"],
            until=old["until"],
            origin=c.book.inbox,
            inbox_start=c.book.inbox,
            study_debit=refresh.fee(old),
        )
        c.template = (g, {"carry": carry})
        c.book = replace(
            c.book,
            prior=old,
            end="segment_failed",
            checkpoints={old["funding"]["anchor"]: self.paid, g.id: span.Meter()},
        )
        self.proof = proof = {
            "schema": timeout.PROOF,
            "grant": g.id,
            "state": hashed("state"),
            "epoch": 39,
            "receipt": hashed("receipt"),
            "request": uuid4(),
            "sent": 0,
            "evidence": hashed("job"),
        }
        c.report.update(
            last_grant=g.id,
            generation=timeout.GENERATION,
            epoch=39,
            continuity_digest=proof["state"],
            terminal_review=proof,
        )
        c.now = old["until"] + 500
        self.enterContext(patch.object(timeout, "EARLIEST", c.now - 10))
        self.enterContext(patch.object(timeout, "UNTIL", c.now + 81000))
        self.enterContext(patch.object(timeout, "PARENT", commitment(timeout.GENERATION, proof, old)))
        c.obj = dict(
            old,
            schema=timeout.SCHEMA,
            allow=timeout.ALLOW,
            id=uuid4(),
            previous=g.id,
            predecessor_span=old["id"],
            generation=timeout.GENERATION,
            reviewed=hashed(proof),
            until=timeout.UNTIL,
            **self.paid.terms(),
        )
        c.obj.pop("refresh")

    def test_same_funds_no_rebilling_or_clock_reset(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertEqual(refresh.fee(c.obj), 0)
        self.assertLessEqual(len(canonical(c.obj).encode()), 2048)
        for k, v in {
            "schema": epoch.CONTINUE,
            "allow": terminal.ALLOW,
            "until": timeout.UNTIL + 1,
            "generation": 65,
            "reading": hashed("other"),
            "pair": hashed("other"),
            "study": uuid4(),
            "funding": dict(self.old["funding"], issued=c.now),
            "previous": uuid4(),
            "reviewed": hashed("other"),
            "terra_spent": 0,
            "paid_micro_cny": 0,
            "initiatives": 3,
            "refresh": self.old["refresh"],
        }.items():
            with self.subTest(field=k), self.assertRaises(Rejected):
                c.bind(**{k: v})
        with self.assertRaises(Rejected):
            c.bind(until=timeout.UNTIL - 1)
        for k, v in {"schema": terminal.PROOF, "receipt": hashed("other"), "grant": uuid4()}.items():
            with patch.dict(self.proof, {k: v}), self.assertRaises(Rejected):
                c.bind(reviewed=hashed(self.proof))
        self.assertFalse(timeout.inherited(c.obj, c.obj, c.now))
        self.assertFalse(timeout.inherited(c.obj, self.old, timeout.EARLIEST - 1))
        self.assertFalse(timeout.inherited(c.obj, self.old, timeout.UNTIL))
        c.book = replace(c.book, end="drain")
        with self.assertRaises(Rejected):
            c.bind()

    def test_dashboard_does_not_label_a_timeout_as_a_protected_file(self):
        c = self.c
        g, info = c.template
        path = self.root / "history"
        path.mkdir(mode=0o700)
        owner.save(path, "sealed", {"ok": False, "generation": timeout.GENERATION})
        frame = {
            "summary": {"phase": "segment_failed"},
            "grant": g.id,
            "digest": self.proof["state"],
            "proof": [self.proof["receipt"]],
        }
        prior = ((path, dict(info, start=c.book.inbox), g), frame)
        current = (self.root / "current", {}, g)
        for expected in ("staged_timeout", "protected_refusal"):
            view = {"active": True, "reserved": 0, "rows": []}
            calls = [{"role": "monolith", "provider": "deepseek", "state": "completed"}]
            with (
                patch.object(readout, "prior_periods", return_value=[prior]),
                patch.object(readout, "call_log", side_effect=[[], calls]),
            ):
                readout.call_view(view, current)
            self.assertNotIn("call_incomplete", view)
            self.assertEqual(view["history"][0]["calls"][0]["incident"], expected)
            frame["proof"] = [hashed("different")]

    def test_only_the_first_block_may_cross_this_failed_parent(self):
        c = self.c
        digest, _, _ = c.bind()
        test = object.__new__(span.Span)
        test.stamp, test.obj, test.terminal = digest, c.obj, self.proof
        test.prior, test.index, test.funded = c.template[0], 0, True
        seal = {
            "generation": c.report["generation"],
            "digest": self.proof["state"],
            "reason": "segment_failed",
            "stopped": True,
            "ok": False,
            "replay_matches": True,
            "automatic_resume": False,
            "pending": {},
        }
        self.assertTrue(test.reviewed_parent(c.report, seal))
        for k, v in {
            "digest": hashed("other"),
            "generation": 65,
            "automatic_resume": True,
            "pending": {"jobs": 1},
            "replay_matches": False,
            "stopped": False,
        }.items():
            with self.subTest(field=k):
                self.assertFalse(test.reviewed_parent(c.report, dict(seal, **{k: v})))
        self.assertFalse(test.reviewed_parent(dict(c.report, crossed_review=self.proof), seal))
        test.index = 1
        self.assertFalse(test.reviewed_parent(c.report, seal))

    def test_readout_and_inbox_limits_across_blocks(self):
        c = self.c
        parent = self.root / ("span-" + self.old["id"])
        parent.mkdir(mode=0o700)
        owner.save(parent, "authority", {"terms": self.old, "stamp": hashed(self.old)})
        g = span.next_grant(
            c.template[0],
            self.paid,
            uuid4(),
            c.now,
            c.now + 10800,
            c.c.c,
            output=50000,
            live=False,
            target=524288,
            terra_target_tokens=400000,
            owl=epoch.OWL,
        )
        auth = {"terms": c.obj, "started": c.now, "terminal": self.proof}
        older = c.template[1]
        previous = c.now
        for i, block in enumerate(range(c.now, timeout.UNTIL, 10800), 1):
            floor = timeout.inbox_start(c.now, block)
            self.assertTrue(previous <= floor <= block)
            self.assertLessEqual(min(block + 10800, timeout.UNTIL) - floor, span.MAXIMUM)
            previous = floor
            carry = dict(
                older["carry"],
                inbox_start=floor,
                span=c.obj["id"],
                block=i,
                until=timeout.UNTIL,
                authority=hashed(c.obj),
            )
            carry.pop("study_debit", None)
            info = {"carry": carry, "start": block}
            seal = {"reason": "segment_failed" if i == 1 else "rounds", "ok": i > 1}
            args = (self.root / "child", auth, info, g, older, seal)
            self.assertFalse(readout.funded_boundary(*args))
            with patch.dict(carry, inbox_start=floor - 1), self.assertRaises(Rejected):
                readout.funded_boundary(*args)
            older = info
        self.assertGreater(previous, c.now)
        with self.assertRaises(Rejected):
            timeout.inbox_start(c.now, timeout.UNTIL)
