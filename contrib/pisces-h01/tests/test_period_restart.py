"""Owner-only restart, immutable interrupted reply and study carry. Synthetic data only."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_idle_recap as fixture
from test_study_refresh import exercise
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity import ledger, restart_review as review
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import TERRA_HOLD
from sandbox import deep_trial, managed_period, period_epoch as epoch
from sandbox import period_restart as restart, period_resume as resume, period_span as span
from monitor import readout


class Restart(unittest.TestCase):
    def setUp(self):
        fx = fixture.Reviewed()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        c = self.c = fx.c
        parent = self.parent = dict(c.obj, generation=73)
        paid = replace(fx.paid, terra=fx.paid.terra + TERRA_HOLD)
        g = self.g = replace(fx.prior, terra_spent=paid.terra)
        prior_hold = 3 * TERRA_HOLD
        carry = dict(c.template[1]["carry"], span=parent["id"], authority=hashed(parent),
                     until=parent["until"], isolated_tokens=prior_hold)
        c.template = (g, {"carry": carry})
        self.spent = replace(paid, terra=paid.terra + TERRA_HOLD, flash=paid.flash + 470)
        c.book = replace(c.book, prior=parent, isolated_tokens=prior_hold,
                         checkpoints={parent["funding"]["anchor"]: self.spent, g.id: span.Meter()})
        c.now = parent["until"] + 200
        root = self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(deep_trial, "ROOT", root))
        self.earlier = exercise(root, c.now - 20000, True)
        self.partial = exercise(root, c.now - 120, False)
        self.passing = exercise(root, c.now - 80, True)
        u = self.last = fixture.held({"synthetic": "reply"})
        u.update(grant=g.id, epoch=32, role="responder", reserved_at=1, presented=2,
                 ended_at=3, state="unknown", wire_hash=hashed("wire"))
        u.pop("quarantine")
        rec = u["receipt"]
        rec.update(grant=g.id, epoch=32, reason="provider_internal_retry", retries=1)
        stamp = c.report["continuity_digest"]
        self.proof = resume.evidence(74, stamp, g.id, 32, u["request"], hashed(rec),
                                     hashed({}), 0, responder=True)
        self.approval = review.Review(
            74, 32, parent["until"] - 100, c.now - 130, c.now + 3600, 3,
            hashed(parent), hashed("mirror"), hashed([74, stamp, g.id, 32, hashed(rec)]),
            hashed(rec), hashed(self.proof))
        self.enterContext(patch.object(review, "APPROVED", (self.approval,)))
        common = dict(grant=g.id, epoch=32)
        good = [dict(common, request=uuid4(), role="monolith", provider="deepseek",
                     state="completed", accounting="known", presented=1,
                     receipt=dict(state="completed", calls=1, remote_end=True,
                                  harness_end=True, usage={"out_tok": 10})) for _ in range(18)]
        self.good = good
        jobs = self.jobs = [dict(common, request=t["request"], role="monolith",
                                 state="finished", result={"code": 0}) for t in good]
        self.ticket = dict(common, state="failed", reason="no_completion", unit=u["request"],
                           ended=4, lease=uuid4())
        things = dict(unit=good + [u], action=jobs, reply=[self.ticket],
                      service=[dict(state="closed", owner=32)])
        self.items = {k: {uuid4(): SimpleNamespace(data=d) for d in v} for k, v in things.items()}
        self.items["unit"] = {u["request"]: SimpleNamespace(data=u) for u in things["unit"]}
        view = self.view = SimpleNamespace(grant=g.id, epoch=32,
                                          items=lambda kind: self.items.get(kind, {}))
        c.report.update(generation=74, epoch=view.epoch, last_grant=g.id,
                        terminal_review=self.proof, confirmed_hash=hashed({}),
                        proofs=[hashed(x["receipt"]) for x in things["unit"]],
                        isolate=hashed(self.proof))
        self.obj = c.obj = restart.terms(c.report, c.book, c.now)

    def test_exact_lease_and_receipt(self):
        c = self.c
        self.assertEqual(resume.finding(self.view, c.report), self.proof)
        self.assertFalse(c.report["ready"])
        self.assertTrue(resume.eligible(c.report, self.obj))
        self.assertEqual(self.obj["refresh"]["trials"], [self.partial, self.passing])
        self.assertEqual(self.obj["refresh"]["peak_micro"], 12 * 231)
        self.assertEqual(self.obj["funding"], self.parent["funding"])
        self.assertLessEqual(len(canonical(self.obj).encode()), 2048)
        self.assertEqual(c.bind()[1], replace(self.spent, flash=self.spent.flash + 12 * 231))
        self.assertEqual(c.book.spent(self.obj), self.spent)
        new = replace(self.g, id=uuid4(), terra_spent=self.spent.terra)
        self.assertEqual(resume.stage(self.view, c.report, new), self.proof)
        self.assertEqual(self.last["state"], "unknown")
        self.assertIsNone(self.last["receipt"]["usage"])
        held = dict(self.last, state="quarantined", quarantine=self.proof)
        self.assertTrue(ledger.quarantined(held))
        self.assertFalse(ledger.quarantined(dict(held, role="recap")))
        self.assertFalse(ledger.quarantined(dict(held, quarantine=dict(self.proof, sent=1))))
        with self.assertRaises(Rejected):
            resume.stage(self.view, c.report, replace(new, terra_spent=4*TERRA_HOLD-1))

    def test_unsettled_or_different_evidence_is_never_an_approval(self):
        self.assertEqual(resume.finding(self.view, self.c.report), self.proof)
        for record, field, altered in (
            (self.jobs[0], "pending", True), (self.jobs[0], "partial", True),
            (self.jobs[1], "request", self.jobs[0]["request"]), (self.jobs[1], "result", None),
            (self.good[0], "accounting", "unknown"), (self.good[0], "epoch", 29),
            (self.last, "role", "recap"), (self.last, "cancel_at", 1),
            (self.last, "response", "partial"), (self.ticket, "composed", 5),
            (self.ticket, "state", "sent"), (self.ticket, "unit", uuid4()),
            (self.last["receipt"], "calls", 0), (self.last["receipt"], "retries", 2),
            (self.c.report, "confirmed_hash", hashed(["sent"])),
            (self.c.report, "generation", 75),
        ):
            with self.subTest(field=field), patch.dict(record, {field: altered}):
                self.assertIsNone(resume.finding(self.view, self.c.report))
        for kind in ("part", "followup", "reply", "migration"):
            extra = dict(state="prepared" if kind == "migration" else "sent", grant=self.g.id)
            with self.subTest(kind=kind), patch.dict(self.items, {kind: {1: SimpleNamespace(data=extra)}}):
                self.assertIsNone(resume.finding(self.view, self.c.report))
        with patch.object(review, "APPROVED", ()):
            self.assertIsNone(resume.finding(self.view, self.c.report))
            self.assertFalse(resume.eligible(self.c.report, self.obj))

    def test_no_debit_omission_new_scope_or_later_expiry(self):
        o = self.obj
        bad = dict(id=uuid4(), previous=uuid4(), allow=resume.RECAP, generation=75,
                   paid_micro_cny=self.spent.flash, terra_spent=self.spent.terra-1,
                   pair=hashed("different"), reading=hashed("different"),
                   initiatives=3, until=o["until"]+1, study=self.earlier, reviewed=hashed("other"),
                   refresh=dict(o["refresh"], trials=[self.passing]))
        for field, value in bad.items():
            with self.subTest(field=field), self.assertRaises(Rejected):
                self.c.bind(**{field: value})
        with self.assertRaises(Rejected):
            restart.terms(self.c.report, self.c.book, o["until"])
        with self.assertRaises(Rejected):
            restart.terms(self.c.report, self.c.book, self.approval.authorized-1)
        with self.assertRaises(Rejected):
            restart.terms(self.c.report, replace(self.c.book, isolated_tokens=0), self.c.now)
        exercise(self.root, self.c.now - 5, True)
        with self.assertRaises(Rejected):
            self.c.bind()

    def test_restart_checks_binding_and_one_use_before_foreground_admission(self):
        c = self.c
        summary = dict(ok=True, started=False, new_calls=0, new_effects=0, automatic_resume=False,
                       paired_only=True, owl=True, rest_ms=0, initiative_limit="unlimited",
                       public_reads="unlimited", span_until=self.obj["until"],
                       paid_micro_cny=self.obj["paid_micro_cny"], terra_spent=self.obj["terra_spent"])
        self.enterContext(patch.object(restart.period_service, "parent", return_value=True))
        self.enterContext(patch.object(epoch, "reconcile", return_value=(c.book, c.template)))
        self.enterContext(patch.object(restart.time, "time", return_value=c.now))
        run = self.enterContext(patch.object(span, "run", return_value=summary))
        def invoke(check, binding=None):
            return restart.run("fixture", self.root, {}, c.report, check=check, binding=binding)
        receipt = invoke(True)
        self.assertTrue(run.call_args.args[-1])
        run.reset_mock()
        with self.assertRaises(Rejected):
            invoke(False, b"0"*64)
        run.assert_not_called()
        binding = receipt["binding"].encode()
        invoke(False, binding)
        self.assertEqual(run.call_args.args[-2:], (canonical(self.obj).encode(), False))
        (self.root / ("span-" + self.obj["id"])).mkdir()
        with self.assertRaises(Rejected):
            invoke(False, binding)
        run.assert_called_once()

    def test_cli_routes_checks_and_starts_under_owner_lock(self):
        with patch.object(managed_period.vault, "locked") as lock, \
             patch.object(managed_period, "status", return_value=self.c.report), \
             patch.object(restart, "run", return_value={}) as run:
            lock.return_value.__enter__.return_value = (self.root, {})
            for mode in ("check-restart", "allow-restart"):
                checked = mode.startswith("check")
                managed_period.entry(mode, "fixture", b"receipt")
                self.assertEqual(run.call_args.kwargs, {"check": checked, "binding": b"receipt"})
            self.assertEqual(lock.return_value.__exit__.call_count, 2)

    def test_owner_view_follows_same_ledger_including_study_and_hold(self):
        c, obj = self.c, self.obj
        folder = self.root / ("span-" + self.parent["id"])
        folder.mkdir(mode=0o700)
        managed_period.save(folder, "authority", dict(terms=self.parent, stamp=hashed(self.parent)))
        auth = dict(terms=obj, stamp=hashed(obj), started=c.now, terminal=self.proof)
        older = c.template[1]
        grant = replace(self.g, id=uuid4(), terra_spent=obj["terra_spent"],
                        flash_paid_micro=obj["paid_micro_cny"])
        for block in (1, 2):
            carry = dict(older["carry"], span=obj["id"], authority=hashed(obj), block=block,
                         study=obj["study"], study_debit=obj["refresh"]["peak_micro"],
                         until=obj["until"], inbox_start=c.now, isolated_tokens=4*TERRA_HOLD)
            info = dict(carry=carry, start=c.now+block)
            seal = dict(ok=block > 1, reason=resume.PHASE if block == 1 else "rounds")
            args = self.root / "current", auth, info, grant, older, seal
            self.assertFalse(readout.funded_boundary(*args))
            with patch.dict(carry, study_debit=0), self.assertRaises(Rejected):
                readout.funded_boundary(*args)
            older = info


class MailBoundary(unittest.TestCase):
    def test_expired_slot_does_not_reopen_the_previous_conversation_window(self):
        approved, = review.APPROVED
        start = approved.authorized + 20
        self.assertEqual(resume.inbox_start(start, start + 5), start)
        self.assertEqual(resume.inbox_start(start, approved.until - 1), start)
        with self.assertRaises(Rejected):
            resume.inbox_start(start, approved.until)
        with self.assertRaises(Rejected):
            resume.inbox_start(approved.authorized - 1, start)
        self.assertFalse(resume.window(dict(schema=resume.SCHEMA, allow=resume.RECAP,
                                          reviewed=approved.proof, generation=74, until=approved.until,
                                          owl=epoch.OWL, reading=hashed("example"), initiatives="unlimited"),
                                       start))
