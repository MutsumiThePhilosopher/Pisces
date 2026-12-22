"""An acknowledged public read is resolved once. All identities and transports here are synthetic."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_period_restart as prior

from monitor import readout
from pisces_h01.codec import Rejected, canonical, hashed, key
from pisces_h01.continuity.journal import Record, uuid4
from pisces_h01.continuity.policy import TERRA_HOLD
from sandbox import managed_period as owner
from sandbox import period_epoch as epoch
from sandbox import period_read_resume as web
from sandbox import period_refresh as refresh
from sandbox import period_restart as restart
from sandbox import period_resume as resume
from sandbox import period_span as span
from sandbox import period_terminal as terminal


class ReviewedRead(unittest.TestCase):
    def setUp(self):
        old = prior.Restart()
        old.setUp()
        self.addCleanup(old.doCleanups)
        self.root, c, parent = old.root, old.c, old.obj
        self.c, self.parent = c, parent
        self.enterContext(patch.object(web, "UNTIL", parent["until"]))
        self.enterContext(patch.object(web, "INBOX", c.now))
        c.now += 600
        grant = self.grant = replace(
            old.g, id=uuid4(), terra_spent=parent["terra_spent"], flash_paid_micro=parent["paid_micro_cny"]
        )
        self.assertTrue(web.cover(grant))
        hold = 4 * TERRA_HOLD
        carry = dict(
            c.template[1]["carry"],
            span=parent["id"],
            authority=hashed(parent),
            study=parent["study"],
            study_debit=refresh.fee(parent),
            until=parent["until"],
            inbox_start=web.INBOX,
            isolated_tokens=hold,
            block=1,
        )
        c.template = (grant, {"carry": carry})
        self.paid = replace(
            old.spent,
            flash=grant.flash_paid_micro + 15 * 107,
            terra=grant.terra_spent,
            submitted=old.spent.submitted + 15,
        )
        self.enterContext(patch.object(web, "PAID", self.paid.flash))
        self.enterContext(patch.object(web, "TERRA", self.paid.terra))
        c.book = replace(
            c.book,
            prior=parent,
            end=web.PHASE,
            isolated_tokens=hold,
            checkpoints={parent["funding"]["anchor"]: self.paid, grant.id: span.Meter()},
        )
        base = {"grant": grant.id, "epoch": 33, "role": "monolith"}
        units, jobs, parts, events = [], [], [], []
        offer = uuid4()
        for i in range(1, 16):
            req, run, call = uuid4(), uuid4(), uuid4()
            rec = {
                "grant": grant.id,
                "request": req,
                "usage": {"out_tok": 7},
                "remote_end": True,
                "harness_end": True,
                "state": "completed",
                "calls": 1,
                "retries": 0,
            }
            units.append(
                dict(
                    base,
                    request=req,
                    receipt=rec,
                    provider="deepseek",
                    mode="tools",
                    accounting="known",
                    presented=1,
                    state="completed",
                )
            )
            a = dict(
                base,
                id=key("proposal", req, call),
                request=req,
                attempts=1,
                call=call,
                run=run,
                state="finished",
                result=hashed(i),
                effects=[],
                pending=None,
            )
            if i in (6, 9):
                a["effects"] = [{"operation": "slack"}]
                parts.append(
                    {
                        "id": uuid4(),
                        "grant": grant.id,
                        "epoch": 33,
                        "purpose": "share",
                        "index": 1,
                        "request": req,
                        "state": "skipped",
                        "reason": "tool_expired" if i == 6 else "cooldown",
                    }
                )
            if i in (5, 15):
                ref = uuid4()
                events.extend(
                    [
                        {
                            "kind": "h01.web.requested",
                            "step_id": ref,
                            "causal_refs": [offer, run],
                            "payload": {"operation": "search", "index": int(i == 15), "digest": hashed(i)},
                        },
                        {
                            "kind": "h01.web.received",
                            "step_id": uuid4(),
                            "causal_refs": [ref],
                            "payload": {"status": "ok" if i == 15 else "denied", "digest": hashed(-i)},
                        },
                    ]
                )
            if i == 5:
                a.update(
                    state="failed", reason="BrokenPipeError", result=None, effects=[{"operation": "web"}]
                )
            if i == 15:
                a.update(
                    state="unknown",
                    reason="unconfirmed_worker",
                    result=None,
                    rc=None,
                    started=2,
                    ended=9,
                    pending={"operation": "web", "at": 4, "id": uuid4(), "intent": hashed(i)},
                    reconciliation="effect_receipts_no_retry",
                    capability="staged_local",
                )
            jobs.append(a)
        self.units, self.jobs, self.parts, self.events = units, jobs, parts, events
        services = [
            {
                "state": "closed",
                "owner": 33,
                "role": "monolith",
                "units": [u["request"] for u in units[s]],
                "jobs": [v["id"] for v in jobs[s]],
            }
            for s in (slice(0, 8), slice(8, None))
        ]
        items = self.items = {}
        for kind, group in {"unit": units, "action": jobs, "part": parts, "service": services}.items():
            items[kind] = {
                entry.get("id", entry.get("request", uuid4())): Record(1, uuid4(), ("private",), entry)
                for entry in group
            }
        self.view = SimpleNamespace(
            grant=grant.id,
            epoch=33,
            items=lambda name: items.get(name, {}),
            get=lambda name, pk, required: items[name][pk],
        )
        self.enterContext(patch.object(web, "_events", return_value=events))
        self.enterContext(patch.object(web, "ACTION", hashed(a)))
        state = hashed("synthetic replay")
        proof = self.proof = {
            "schema": web.PROOF,
            "grant": grant.id,
            "epoch": 33,
            "state": state,
            "request": req,
            "receipt": hashed(rec),
            "action": a["id"],
            "prior": items["action"][a["id"]].ref,
            "requested": events[-2]["step_id"],
            "observed": events[-1]["step_id"],
            "evidence": hashed([a, events, parts]),
            "sent": 0,
        }
        approved = replace(
            web.APPROVED,
            closed=c.now - 300,
            authorized=c.now - 120,
            until=web.UNTIL,
            parent=hashed(parent),
            outer=hashed("synthetic mirror"),
            proof=hashed(proof),
            anchor=hashed([grant.id, state, hashed(rec)]),
            receipt=hashed(rec),
        )
        self.enterContext(patch.object(web, "APPROVED", approved))
        c.report.update(
            epoch=33,
            generation=75,
            continuity_digest=state,
            last_grant=grant.id,
            terminal_review=proof,
            confirmed_hash=hashed({}),
            prefix=web.PREFIX.copy(),
            pending=web.PENDING.copy(),
            proofs=[hashed(u["receipt"]) for u in units],
            isolate=hashed(proof),
        )
        c.obj = self.obj = restart.terms(c.report, c.book, c.now)
        self.next = replace(
            grant,
            id=key("span-block", web.identifier(), 0, state),
            flash_paid_micro=self.paid.flash,
            until_ms=(web.UNTIL - 100) * 1000,
        )
        self.seal = {
            "generation": 75,
            "epoch": 33,
            "ok": False,
            "reason": web.PHASE,
            "pending": web.PENDING,
            "stopped": True,
            "replay_matches": True,
            "automatic_resume": False,
            "digest": state,
        }

    def test_exact_balance_no_recharge_or_additional_terra_hold(self):
        c, obj = self.c, self.obj
        self.assertEqual(terminal.finding(self.view, c.report), self.proof)
        self.assertEqual(c.bind()[1], self.paid)
        self.assertTrue(epoch.continuation(obj, "force"))
        self.assertFalse(epoch.continuation(obj, resume.PHASE))
        self.assertFalse(resume.explicit(obj))
        self.assertEqual(refresh.fee(obj), 0)
        self.assertNotIn("refresh", obj)
        self.assertEqual(obj["study"], self.parent["study"])
        self.assertEqual(obj["funding"], self.parent["funding"])
        self.assertEqual(web.inbox_start(c.now, c.now + 20), web.INBOX)
        self.assertEqual(restart.terms(c.report, c.book, c.now + 12), obj)
        self.assertFalse(c.report["ready"])
        self.assertEqual(resume.stage(self.view, c.report, self.next), self.proof)
        self.assertEqual(self.jobs[-1]["state"], "unknown")

    def test_mutated_receipts_and_unrelated_pending_effects_are_refused(self):
        for row, field, new in (
            (self.events[-1], "causal_refs", [self.events[0]["step_id"]]),
            (self.events[-1]["payload"], "status", "denied"),
            (self.events[-2]["payload"], "index", 0),
            (self.jobs[-1]["pending"], "operation", "slack"),
            (self.jobs[-1], "attempts", 2),
            (self.jobs[5], "partial", True),
            (self.jobs[4], "reason", "other"),
            (self.jobs[1], "effects", [{"operation": "publish"}]),
            (self.parts[0], "out", uuid4()),
            (self.parts[1], "state", "sent"),
            (self.units[2], "accounting", "unknown"),
            (self.units[-1]["receipt"], "usage", None),
            (self.c.report, "generation", 76),
            (self.c.report, "prefix", {}),
            (self.c.report, "confirmed_hash", hashed(["post"])),
        ):
            with self.subTest(field=field), patch.dict(row, {field: new}):
                self.assertIsNone(terminal.finding(self.view, self.c.report))
        for kind in ("reply", "migration", "followup"):
            item = SimpleNamespace(data={"grant": self.grant.id, "state": "prepared"})
            with patch.dict(self.items, {kind: {1: item}}):
                self.assertIsNone(terminal.finding(self.view, self.c.report))
        with patch.object(web, "_events", return_value=self.events[:-1]), self.assertRaises(Rejected):
            resume.stage(self.view, self.c.report, self.next)

    def test_no_extension_new_window_more_credit_or_different_identity(self):
        bad = {
            "allow": resume.RECAP,
            "study": uuid4(),
            "id": uuid4(),
            "until": web.UNTIL + 1,
            "reading": hashed("other"),
            "pair": hashed("other"),
            "initiatives": 3,
            "paid_micro_cny": self.paid.flash - 1,
            "terra_spent": self.paid.terra - 1,
            "refresh": self.parent["refresh"],
            "reviewed": hashed("other"),
            "generation": 76,
        }
        for k, v in bad.items():
            with self.subTest(field=k), self.assertRaises(Rejected):
                self.c.bind(**{k: v})
        for when in (web.APPROVED.authorized - 1, web.UNTIL - span.MINIMUM + 1):
            with self.assertRaises(Rejected):
                restart.terms(self.c.report, self.c.book, when)
        for change in ({"end": "drain"}, {"isolated_tokens": 3 * TERRA_HOLD}):
            with self.assertRaises(Rejected):
                restart.terms(self.c.report, replace(self.c.book, **change), self.c.now)
        with self.assertRaises(Rejected):
            resume.stage(self.view, self.c.report, replace(self.next, id=uuid4()))
        with patch.dict(self.c.report, isolate=hashed("other")), self.assertRaises(Rejected):
            resume.stage(self.view, self.c.report, self.next)

    def test_only_first_child_with_bound_seal_can_append_once(self):
        s = object.__new__(span.Span)
        s.index, s.obj, s.stamp, s.terminal, s.crossing, s.prior, s.funded = (
            0,
            self.obj,
            hashed(self.obj),
            self.proof,
            None,
            self.grant,
            True,
        )
        self.assertTrue(s.reviewed_parent(self.c.report, self.seal))
        s.index = 1
        self.assertFalse(s.reviewed_parent(self.c.report, self.seal))
        s.index = 0
        for changes in (
            {"reason": "drain"},
            {"epoch": 34},
            {"stopped": False},
            {"pending": resume.PENDING},
            {"automatic_resume": True},
            {"recovered": True},
        ):
            self.assertFalse(s.reviewed_parent(self.c.report, dict(self.seal, **changes)))
        journal = SimpleNamespace(get=self.view.get, epoch=34, grant=self.next.id, emit=Mock())
        with patch.object(journal, "grant", uuid4()), self.assertRaises(Rejected):
            resume.record(journal, self.proof)
        resume.record(journal, self.proof)
        (kind, updates, refs, facts) = journal.emit.call_args.args
        self.assertEqual(kind, "action.reconciled")
        self.assertEqual(refs, [self.proof[k] for k in ("prior", "requested", "observed")])
        self.assertFalse(facts["worker_result"] or facts["replayed"])
        changed = updates[0]["data"]
        self.assertEqual(changed["state"], "cancelled")
        self.assertIsNone(changed["pending"])
        self.assertIsNone(changed["result"])
        self.assertIsNone(changed["rc"])
        self.assertEqual(self.jobs[-1]["state"], "unknown")
        with patch.dict(self.jobs[-1], changed), self.assertRaises(Rejected):
            resume.record(journal, self.proof)
        journal.emit.assert_called_once()

    def test_inbox_and_display_use_same_budget_and_confirmed_seal(self):
        c = self.c
        folder = self.root / ("span-" + self.parent["id"])
        folder.mkdir(mode=0o700)
        owner.save(folder, "authority", {"terms": self.parent, "stamp": hashed(self.parent)})
        auth = {"terms": self.obj, "stamp": hashed(self.obj), "started": c.now, "terminal": self.proof}
        old = c.template[1]
        for i in (1, 2):
            carry = dict(
                old["carry"],
                span=self.obj["id"],
                authority=auth["stamp"],
                block=i,
                study=self.obj["study"],
                until=web.UNTIL,
                inbox_start=web.INBOX,
            )
            carry.pop("study_debit", None)
            info = {"carry": carry, "start": c.now + i}
            seal = self.seal if i == 1 else {"ok": True, "reason": "rounds"}
            args = self.root / "current", auth, info, self.next, old, seal
            self.assertFalse(readout.funded_boundary(*args))
            for changes in (
                {"study_debit": 1},
                {"inbox_start": c.now},
                {"isolated_tokens": 5 * TERRA_HOLD},
            ):
                with patch.dict(carry, changes), self.assertRaises(Rejected):
                    readout.funded_boundary(*args)
            old = info

    def test_check_is_non_consuming_and_start_requires_matching_unused_binding(self):
        c = self.c
        summary = {
            "ok": True,
            "started": False,
            "new_calls": 0,
            "new_effects": 0,
            "automatic_resume": False,
            "paired_only": True,
            "owl": True,
            "rest_ms": 0,
            "initiative_limit": "unlimited",
            "public_reads": "unlimited",
            "span_until": web.UNTIL,
            "paid_micro_cny": self.paid.flash,
            "terra_spent": self.paid.terra,
        }
        self.enterContext(patch.object(restart.period_service, "parent", return_value=True))
        self.enterContext(patch.object(epoch, "reconcile", return_value=(c.book, c.template)))
        self.enterContext(patch.object(restart.time, "time", return_value=c.now))
        self.enterContext(patch.object(restart, "studies", side_effect=AssertionError("extra debit")))
        run = self.enterContext(patch.object(span, "run", return_value=summary))

        def launch(check, binding=None):
            return restart.run("fixture", self.root, {}, c.report, check=check, binding=binding)

        receipt = launch(True)
        self.assertEqual((receipt["study_micro"], receipt["isolated_tokens"]), (0, 4 * TERRA_HOLD))
        run.reset_mock()
        with self.assertRaises(Rejected):
            launch(False, b"wrong")
        run.assert_not_called()
        binding = receipt["binding"].encode()
        launch(False, binding)
        self.assertEqual(run.call_args.args[-2:], (canonical(self.obj).encode(), False))
        (self.root / ("span-" + self.obj["id"])).mkdir()
        with self.assertRaises(Rejected):
            launch(False, binding)
        run.assert_called_once()
