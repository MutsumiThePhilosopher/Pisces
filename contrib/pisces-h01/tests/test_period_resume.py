"""No network, actual journal, controller replay and same-budget admission checks."""

import asyncio
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_period_sharing as fixture
from continuity_fixture import AsyncCase, invoke

from monitor import readout
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt, lost_terra, quarantined, unknown
from pisces_h01.continuity.policy import MIXED, TERRA_HOLD, TERRA_TOTAL, UNLIMITED
from sandbox import continuity_vault as cv
from sandbox import managed_period as owner
from sandbox import period_epoch as epoch
from sandbox import period_resume as resume
from sandbox import period_span as span
from sandbox import period_terminal as terminal


class Isolation(AsyncCase):
    def test_original_uncertainty_survives_new_owner_replay_and_late_receipt(self):
        async def exercise():
            async def lost(packet, activity, _):
                self.assertTrue(gate.ledger.cancel(packet.envelope["request"]))
                return unknown(packet, "compat_lost")

            async with self.env(respond=lost) as (j, t, gate, provider):
                out = await gate.submit(invoke(t))
                self.assertEqual(len(provider.calls), 1)
                self.assertFalse(out.usable)
                self.assertTrue(needs_reconciliation(j))
                self.assertEqual(list(gate.ledger.pending()), [out.id])
                with self.assertRaises(Rejected):
                    await gate.submit(invoke(t))
                packet = provider.calls[0][0]
                old = out.receipt.wire()
                self.assertTrue(lost_terra(old))
                for field, value in (
                    ("remote_end", True),
                    ("harness_end", True),
                    ("calls", 0),
                    ("activity_hash", hashed("a")),
                    ("first_ms", 0),
                    ("reason", "idle_timeout"),
                    ("usage", {}),
                    ("protocol", {}),
                    ("result_hash", hashed("made up")),
                    ("provider", "deepseek"),
                ):
                    self.assertFalse(lost_terra(dict(old, **{field: value})))
            before = replay(self.control)
            state = before.checksum()
            report = {
                "generation": 69,
                "ready": False,
                "pending": resume.PENDING,
                "epoch": before.epoch,
                "proofs": [hashed(old)],
                "last_grant": before.grant,
                "continuity_digest": state,
                "confirmed_hash": hashed({}),
            }
            proof = resume.finding(before, report)
            self.assertTrue(proof)
            report.update(terminal_review=proof, isolate=hashed(proof))
            grant = SimpleNamespace(
                purpose="private",
                managed_image=True,
                paired_dm=True,
                policy_version=MIXED,
                initiative_limit=UNLIMITED,
                terra_spent=TERRA_HOLD,
                id=uuid4(),
            )
            self.assertEqual(resume.stage(before, report, grant), proof)
            for field, value in (
                ("terra_spent", TERRA_HOLD - 1),
                ("managed_image", False),
                ("id", before.grant),
                ("paired_dm", False),
                ("initiative_limit", 1),
            ):
                with (
                    self.subTest(field=field),
                    patch.object(grant, field, value),
                    self.assertRaises(Rejected),
                ):
                    resume.stage(before, report, grant)
            with self.assertRaises(Rejected):
                resume.stage(before, dict(report, isolate=hashed("stale")), grant)
            with self.assertRaises(Rejected):
                resume.stage(before, dict(report, terminal_review=None), grant)
            for field, value in (
                ("generation", 67),
                ("epoch", before.epoch + 1),
                ("pending", dict(resume.PENDING, action=1)),
                ("ready", True),
                ("confirmed_hash", hashed("unconfirmed")),
                ("proofs", []),
            ):
                self.assertIsNone(resume.finding(before, dict(report, **{field: value})))
            self.assertEqual(replay(self.control).checksum(), state)
            journal = Journal(self.control)
            with journal.owner("sample", grant.id, domain="synthetic"):
                resume.record(journal, proof)
                self.assertFalse(needs_reconciliation(journal))
                with self.assertRaises(Rejected):
                    resume.record(journal, proof)
                late = bound_receipt(
                    packet,
                    "completed",
                    effective="max",
                    response="never run",
                    activity=uuid4(),
                    usage={"in_tok": 4, "out_tok": 2},
                )
                gate.ledger.j = journal
                with self.assertRaisesRegex(Rejected, "conflicting_receipt"):
                    gate.ledger.settle(late, 303001)
                self.assertFalse(gate.ledger.pending())
            after = replay(self.control)
            u = after.get("unit", out.id).data
            self.assertEqual((u["accounting"], u["receipt"]), ("unknown", old))
            self.assertTrue(quarantined(u))
            self.assertFalse(any(cv.unsettled(after).values()))
            self.assertEqual(before.get("unit", out.id).data["state"], "unknown")
            self.assertEqual(len(provider.calls), 1)
            self.assertEqual(len(after.order), len(before.order) + 2)
            for field, value in (
                ("receipt", hashed("other")),
                ("request", uuid4()),
                ("hold", 0),
                ("grant", uuid4()),
                ("epoch", before.epoch + 1),
            ):
                self.assertFalse(quarantined(dict(u, quarantine=dict(proof, **{field: value}))))
            async with self.env(journal=journal) as (_new, thread, next_gate, following):
                out2 = await next_gate.submit(invoke(thread))
                self.assertTrue(out2.usable)
                self.assertEqual(len(following.calls), 1)
                self.assertNotEqual(out.id, out2.id)

        asyncio.run(asyncio.wait_for(exercise(), 90))


class Handoff(unittest.TestCase):
    def setUp(self):
        case = fixture.PairedSharing()
        case.setUp()
        self.addCleanup(case.doCleanups)
        c = self.c = case.c
        self.case = case
        self.enterContext(patch.object(resume, "EARLIEST", c.now - 1))
        self.enterContext(patch.object(resume, "UNTIL", c.obj["until"]))
        parent = self.parent = c.obj
        self.enterContext(patch.object(resume, "PARENT", hashed(parent)))
        prior = self.prior = case.grant()
        carry = dict(
            c.template[1]["carry"],
            authority=hashed(parent),
            span=parent["id"],
            block=1,
            owl=epoch.OWL,
            material=parent["material"],
            study=parent["study"],
        )
        c.template = (prior, {"carry": carry})
        c.report.update(
            last_grant=prior.id,
            generation=68,
            epoch=25,
            ready=False,
            old_incomplete=False,
            pending_periods=0,
            pending=resume.PENDING,
        )
        state = c.report["continuity_digest"]
        self.proof = p = resume.evidence(
            68, state, prior.id, 25, uuid4(), hashed("lost"), hashed("sent"), 3
        )
        self.enterContext(
            patch.object(resume, "ANCHOR", hashed([68, state, prior.id, 25, p["receipt"]]))
        )
        c.report["terminal_review"] = p
        self.paid = paid = replace(case.paid, terra=2508054, flash=13013189, groups=4)
        c.book = replace(
            c.book,
            prior=parent,
            end=resume.PHASE,
            checkpoints={parent["funding"]["anchor"]: paid, prior.id: span.Meter()},
        )
        c.obj = dict(
            parent,
            schema=resume.SCHEMA,
            allow=resume.ALLOW,
            id=uuid4(),
            predecessor_span=parent["id"],
            previous=prior.id,
            generation=68,
            reviewed=hashed(p),
            **paid.terms(unlimited=True),
        )

    def test_inherited_budget_and_failure_are_both_bound(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertFalse(c.report["ready"])
        self.assertTrue(terminal.matches(c.obj, self.proof))
        self.assertLessEqual(len(canonical(c.obj).encode()), 2048)
        for k, v in {
            "generation": 69,
            "schema": epoch.sharing.SCHEMA,
            "allow": epoch.FOLLOW,
            "initiatives": 1,
            "study": uuid4(),
            "previous": uuid4(),
            "pair": hashed("wrong"),
            "target": hashed("new"),
            "reading": hashed("other"),
            "paid_micro_cny": self.paid.flash - 1,
            "terra_spent": self.paid.terra - 1,
            "until": c.obj["until"] + 1,
            "reviewed": hashed("different"),
        }.items():
            with self.subTest(k=k), self.assertRaises(Rejected):
                c.bind(**{k: v})
        for k, v in {
            "ready": True,
            "old_incomplete": True,
            "pending_periods": 1,
            "pending": dict(resume.PENDING, part=1),
            "crossed_review": self.proof,
            "queue_review": self.proof,
            "terminal_review": dict(self.proof, hold=0),
        }.items():
            with self.subTest(k=k), patch.dict(c.report, {k: v}), self.assertRaises(Rejected):
                c.bind()
        for reason in ("drain", "operator_stop", "segment_failed", "budget", "rounds"):
            with patch.object(c, "book", replace(c.book, end=reason)), self.assertRaises(Rejected):
                c.bind()
        self.assertFalse(resume.window(c.obj, c.obj["until"]))
        self.assertFalse(resume.window(c.obj, resume.EARLIEST - 1))

    def test_not_a_blanket_unknown_exception(self):
        m = span.Meter(terra=1508054, flash=13013189)
        sample = {"in_tok": None, "out_tok": None, "state": "unknown"}
        row = {
            "id": self.proof["request"],
            "provider": "codex",
            "resolved": False,
            "withdrawn": False,
            "sample": sample,
        }

        def meter(rows, held):
            return m.add(rows, 0, 1, 0, isolated=held)

        charged = meter([row], row["id"])
        self.assertEqual((charged.terra, charged.submitted, charged.unsubmitted), (2508054, 1, 0))
        self.assertEqual(charged.flash, m.flash)
        self.assertTrue(replace(charged, terra=TERRA_TOTAL - TERRA_HOLD).room(50000, target=524288))
        self.assertFalse(replace(charged, terra=TERRA_TOTAL - TERRA_HOLD + 1).room(50000, target=524288))
        for rows, held in (
            ([row], None),
            ([row], uuid4()),
            ([row, row], row["id"]),
            ([], row["id"]),
            ([dict(row, provider="deepseek")], row["id"]),
            ([dict(row, withdrawn=True)], row["id"]),
            ([dict(row, sample=dict(sample, in_tok=1))], row["id"]),
        ):
            with self.assertRaises(Rejected):
                meter(rows, held)

    def test_display_separates_usage_from_reserved_amounts(self):
        from sandbox.period_status import terra_budget

        data = terra_budget(2508054, TERRA_HOLD, 123, TERRA_HOLD)
        self.assertEqual(data["total_tokens"], 1508177)
        self.assertEqual(data["prior_tokens"], 1508054)
        self.assertEqual(data["isolated_tokens"], TERRA_HOLD)
        self.assertEqual(data["pending_tokens"], TERRA_HOLD)
        for bad in (-1, 1, 3 * TERRA_HOLD):
            with self.assertRaises(Rejected):
                terra_budget(2508054, bad, 0, 0)

    def mirror(self):
        c, g = self.c, self.prior
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root / ("span-" + self.parent["id"])
        path = root / ("v2-" + g.id)
        for d in (folder, path):
            d.mkdir(mode=0o700)
        auth = {"terms": self.parent, "stamp": hashed(self.parent), "started": c.now - 60}
        end = {
            "reason": resume.PHASE,
            "stopped": True,
            "ok": False,
            "automatic_resume": False,
            "until": c.obj["until"],
            "blocks": 1,
            "ended": c.now - 1,
        }
        owner.save(folder, "authority", auth)
        owner.save(folder, "closed", end)
        info = dict(
            c.template[1],
            previous=67,
            authority=asdict(g),
            root=uuid4(),
            instance=uuid4(),
            original_guard=c.obj["guard"],
            start=c.now - 55,
        )
        owner.save(path, "grant", info)
        results, attempts, statuses, sent = [], [], {}, {}
        for i in range(1, 104):
            req = uuid4()
            base = {
                "epoch": 25,
                "grant": g.id,
                "request": req,
                "model": g.profiles[0].model,
                "provider": "codex",
            }
            ticket = dict(
                base,
                ordinal=i,
                policy=g.fingerprint,
                role="monolith",
                effort="max",
                inactivity_ms=300000,
                receive=g.receive,
                held=None,
            )
            owner.save(path, f"reservation-{i:03}", ticket)
            r = dict(
                base,
                generation=3,
                activity_hash=None,
                protocol=None,
                first_ms=None,
                calls=None,
                remote_end=i != 103,
                harness_end=i != 103,
                retries=0,
                reason=None,
                state="completed",
                usage={"in_tok": 300, "out_tok": 10},
                result_hash=hashed([None, ()]),
            )
            if i == 103:
                r.update(reason="compat_lost", state="unknown", usage=None, retries=None)
            if i in (5, 30, 87):
                r.update(reason="changed_before_send", state="rejected", usage=None, calls=0)
            if i in (4, 6, 8):
                key = uuid4()
                attempts.append(
                    {
                        "key": key,
                        "request": req,
                        "grant": g.id,
                        "index": 1,
                        "purpose": "share" if i == 4 else "reply",
                    }
                )
                owner.save(path, "mail-attempt-" + key, attempts[-1])
                owner.save(
                    path, "mail-receipt-" + key, {"grant": g.id, "key": key, "status": "delivered"}
                )
                statuses[key] = "delivered"
                sent[key] = "sent"
            owner.save(path, f"receipt-{i:03}", r)
            results.append(hashed(r))
        state = c.report["continuity_digest"]
        s = {
            "phase": resume.PHASE,
            "started": 11,
            "ended": 11,
            "failures": [],
            "unanswered": 0,
            "tools": 0,
            "mailbox": 0,
            "queued": 0,
            "inflight": 0,
            "computing": False,
            "role": None,
            "epoch": 25,
            "grant": g.id,
        }
        mail = {
            "attempts": 3,
            "sent": 3,
            "proof": hashed(statuses),
            "fault": False,
            "unknown": False,
            "simulated": 0,
        }
        frame = {
            "root": info["root"],
            "grant": g.id,
            "proof": results,
            "summary": s,
            "mail": mail,
            "digest": state,
            "epoch": 25,
            "confirmed_hash": hashed(sent),
            "report": {"used": 103, "pending": [req]},
        }
        seal = dict(
            end,
            generation=68,
            epoch=25,
            digest=state,
            replay_matches=True,
            pending=resume.PENDING,
            reserved=103,
            mail=mail,
            failures=[],
            root=info["root"],
            compatibility={"prefix": c.report["prefix"]},
        )
        owner.save(path, "drained", frame)
        owner.save(path, "sealed", seal)
        info, frame = owner.receipts(path)
        proof = resume.evidence(68, state, g.id, 25, req, results[-1], hashed(sent), 3)
        self.enterContext(patch.object(resume, "ANCHOR", hashed([68, state, g.id, 25, results[-1]])))
        self.enterContext(patch.object(resume, "OUTER", hashed([info, frame, seal, auth, end])))
        self.enterContext(patch.object(resume, "FIRST_TICKET", hashed(ticket)))
        self.enterContext(
            patch.object(resume, "FIRST_MAIL", hashed(sorted(attempts, key=lambda x: x["key"])))
        )
        return path, info, frame, seal, proof

    def test_full_mirror_no_missing_effect_and_no_refund(self):
        path, info, frame, seal, p = self.mirror()
        args = (path, info, frame, seal, p)
        self.assertTrue(terminal.verify(*args))
        from sandbox import period_status

        rows = list(period_status.usage_rows(path, self.prior))
        total = span.Meter().add(rows, 1, 11, 0, unlimited=True, isolated=p["request"])
        self.assertEqual(
            (total.submitted, total.unsubmitted, total.terra), (100, 3, 99 * 310 + TERRA_HOLD)
        )
        for record, changes in (
            (seal, {"digest": hashed("bad"), "generation": 69, "replay_matches": False}),
            (frame["summary"], {"tools": 1, "unanswered": 1, "queued": 1}),
            (frame["mail"], {"unknown": True, "fault": True, "sent": 2}),
            (p, {"request": uuid4(), "receipt": hashed("other"), "sent": 0, "hold": 0}),
        ):
            for field, value in changes.items():
                with (
                    self.subTest(field=field),
                    patch.dict(record, {field: value}),
                    self.assertRaises(Rejected),
                ):
                    terminal.verify(*args)
        for marker in ("halt", "owner-revoked", "drain", "returned", "stage"):
            (path / marker).touch()
            with self.subTest(marker=marker), self.assertRaises(Rejected):
                terminal.verify(*args)
            (path / marker).unlink()
        f = next(path.glob("mail-receipt-*"))
        ack = owner.read(f)
        f.unlink()
        owner.save(path, f.name, dict(ack, status="unconfirmed"))
        with self.assertRaises(Rejected):
            terminal.verify(*args)
        with self.assertRaises(Rejected):
            owner.receipts(path)

    def test_recount_and_readout_require_the_immediate_authorized_child(self):
        path, info, frame, seal, p = self.mirror()
        c = self.c
        obj = dict(c.obj, reviewed=hashed(p))
        self.enterContext(patch.object(resume, "inbox_start", lambda a, b: a))
        auth = {"terms": obj, "started": c.now, "stamp": hashed(obj), "terminal": p}
        folder = path.parent / ("span-" + obj["id"])
        folder.mkdir(mode=0o700)
        owner.save(folder, "authority", auth)
        carry = dict(
            info["carry"],
            previous=self.prior.id,
            span=obj["id"],
            authority=hashed(obj),
            inbox_start=c.now,
        )
        child = dict(
            info,
            carry=carry,
            previous=68,
            start=c.now + 1,
            end=c.now + 301,
            previous_digest=seal["digest"],
        )
        g = self.case.grant(self.paid)
        self.assertTrue(terminal.linked(path, info, frame, seal, child, auth))
        self.assertFalse(readout.funded_boundary(folder, auth, child, g, info, seal))
        self.assertEqual(
            next(readout.prior_periods((path.parent / ("v2-" + g.id), child, g)))[0][0], path
        )
        with patch.dict(carry, block=2), self.assertRaises(Rejected):
            terminal.linked(path, info, frame, seal, child, auth)
        with patch.dict(seal, reason="drain"), self.assertRaises(Rejected):
            readout.funded_boundary(folder, auth, child, g, info, seal)

    def test_history_checks_each_seal_without_reclassifying_the_current_one(self):
        c = self.c
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        older = uuid4()
        previous = {
            "generation": 67,
            "epoch": 24,
            "ok": True,
            "stopped": True,
            "replay_matches": True,
            "automatic_resume": False,
            "digest": hashed(older),
            "pending": dict.fromkeys(resume.PENDING, 0),
            "compatibility": {"prefix": {"sha256": self.parent["prefix"]}},
        }
        for grant, terms in (
            (self.prior.id, self.parent),
            (self.parent["previous"], {"schema": "legacy", "id": older}),
        ):
            folder = root / ("span-" + terms["id"])
            period = root / ("v2-" + grant)
            for directory in (folder, period):
                directory.mkdir(mode=0o700)
            owner.save(folder, "authority", {"terms": terms})
            owner.save(period, "grant", {"carry": {"span": terms["id"]}})
        sealed = root / ("v2-" + self.parent["previous"])
        self.enterContext(patch.object(epoch, "closed", return_value=(self.parent, {}, resume.PHASE)))
        archive = self.enterContext(
            patch.object(epoch.period_window, "archived", return_value=({}, {}, 0))
        )
        for changes, expected in (
            ({}, True),
            ({"stopped": False}, False),
            ({"ok": False}, False),
            ({"pending": resume.PENDING}, False),
            ({"replay_matches": False}, False),
        ):
            owner.save(sealed, "sealed", dict(previous, **changes))
            epoch.history(root, c.report, c.now)
            old = archive.call_args.args[1]
            self.assertIs(old["ready"], expected)
            self.assertEqual(old["generation"], 67)
            self.assertIsNone(old["terminal_review"])
            self.assertFalse(c.report["ready"])
            self.assertEqual(c.report["pending"], resume.PENDING)
            self.assertEqual(c.report["terminal_review"], self.proof)
            (sealed / "sealed").unlink()
