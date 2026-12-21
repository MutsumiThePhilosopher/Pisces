"""First-call Terra timeout with no output, action, or correspondence. Offline only."""

import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

import test_paired_public as fixture
from continuity_fixture import AsyncCase
from monitor import readout
from pisces_h01 import limits
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.ledger import idle_recap, quarantined, recap_timeout
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import TERRA_HOLD
from sandbox import managed_period as owner, period_cadence as cadence
from sandbox import (
    period_resume as resume,
    period_span as span,
    period_terminal as terminal,
)
from test_managed_native import bash


def unknown(binding):
    return dict(
        binding,
        generation=4,
        state="unknown",
        reason="idle_timeout",
        usage=None,
        calls=None,
        first_ms=None,
        retries=0,
        remote_end=False,
        harness_end=True,
        result_hash=hashed([None, ()]),
        activity_hash=hashed("ack"),
        effort="high",
        effort_basis="request_ack",
        protocol=dict(
            capacity={
                "input_tokens": 3020,
                "effective_tokens": 400000,
                "reserved_output_tokens": 2048,
                "framing_tokens": 160,
                "uncertainty_tokens": 256,
            },
            input_kind="cold",
            effort_field="turn/start.effort",
            usage_basis="ephemeral",
            wire_bytes=4800,
        ),
    )


def held(prompt):
    binding = dict(
        grant=uuid4(), epoch=1, request=uuid4(), model="fake", provider="codex"
    )
    rec = unknown(binding)
    proof = resume.evidence(
        72,
        hashed("snapshot"),
        binding["grant"],
        1,
        binding["request"],
        hashed(rec),
        hashed({}),
        0,
        recap=True,
    )
    return dict(
        binding,
        receipt=rec,
        generation=4,
        accounting="unknown",
        role="recap",
        effort="high",
        inactivity_ms=63000,
        receive=2048,
        state="quarantined",
        quarantine=proof,
        manifest=dict(
            included=[dict(kind="native", hash=hashed(prompt))],
            capacity=rec["protocol"]["capacity"],
        ),
    )


class Reviewed(unittest.TestCase):
    def setUp(self):
        fx = fixture.PublicBoundary()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        c = self.c = fx.c
        parent = self.parent = c.obj
        g = self.prior = fx.grant()
        self.enterContext(patch.object(resume, "inbox_start", lambda when, _: when))
        carry = dict(
            c.template[1]["carry"],
            span=parent["id"],
            authority=hashed(parent),
            reading=parent["reading"],
            isolated_tokens=TERRA_HOLD,
            previous=parent["previous"],
            prior_requests=20,
            prior_rounds=1,
        )
        c.template = (g, {"carry": carry})
        payment = self.paid = replace(
            fx.paid,
            terra=fx.paid.terra + TERRA_HOLD,
            submitted=fx.paid.submitted + 1,
            rounds=fx.paid.rounds + 1,
        )
        c.book = replace(
            c.book,
            prior=parent,
            end=resume.PHASE,
            checkpoints={parent["funding"]["anchor"]: payment, g.id: span.Meter()},
        )
        req = uuid4()
        self.base = dict(
            grant=g.id,
            epoch=29,
            provider="codex",
            request=req,
            model=g.profiles[0].model,
        )
        self.rec = unknown(self.base)
        self.proof = proof = resume.evidence(
            72,
            c.report["continuity_digest"],
            g.id,
            29,
            req,
            hashed(self.rec),
            hashed({}),
            0,
            recap=True,
        )
        c.report.update(
            generation=72,
            epoch=29,
            ready=False,
            pending=resume.PENDING,
            pending_periods=0,
            old_incomplete=False,
            last_grant=g.id,
            terminal_review=proof,
        )
        c.obj = dict(
            parent,
            schema=resume.SCHEMA,
            allow=resume.RECAP,
            generation=72,
            id=uuid4(),
            previous=g.id,
            predecessor_span=parent["id"],
            reviewed=hashed(proof),
            **payment.terms(unlimited=True),
        )

    def test_one_bound_hold_preserves_public_scope_without_making_preflight_ready(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertFalse(c.report["ready"])
        self.assertTrue(resume.eligible(c.report, c.obj))
        grant = replace(self.prior, id=uuid4(), terra_spent=self.paid.terra)
        self.assertEqual(cadence.authorize(c.obj, grant), grant)
        self.assertLess(len(canonical(c.obj).encode()), 2048)
        for k, v in [
            ("allow", resume.ALLOW),
            ("allow", cadence.READ),
            ("reading", hashed("changed")),
            ("terra_spent", self.paid.terra - 1),
            ("paid_micro_cny", 0),
            ("until", c.obj["until"] + 1),
            ("initiatives", 1),
            ("reviewed", hashed("wrong")),
            ("pair", hashed("other")),
        ]:
            with self.subTest(k=k), self.assertRaises(Rejected):
                c.bind(**{k: v})
        for k, v in [
            ("pending", dict(resume.PENDING, action=1)),
            ("ready", True),
            ("terminal_review", dict(self.proof, recap=False)),
            ("pending_periods", 1),
        ]:
            with (
                self.subTest(k=k),
                patch.dict(c.report, {k: v}),
                self.assertRaises(Rejected),
            ):
                c.bind()
        self.assertFalse(
            resume.inherited(c.obj, dict(self.parent, allow=cadence.ALLOW), c.now)
        )

    def test_audit_replay_rechecks_the_same_receipt_and_pending_set(self):
        g = self.prior
        data = held({"test": "recap"})
        data.update(
            self.base,
            receipt=self.rec,
            state="unknown",
            reserved_at=2,
            presented=3,
            cancel_at=4,
            ended_at=5,
            wire_hash=hashed("request"),
        )
        data.pop("quarantine")
        units = {data["request"]: SimpleNamespace(data=data)}
        items = {"unit": units}
        view = SimpleNamespace(grant=g.id, epoch=29, items=lambda k: items.get(k, {}))
        report = dict(
            self.c.report,
            proofs=[hashed(self.rec)],
            confirmed_hash=hashed({}),
            isolate=hashed(self.proof),
        )
        proposed = replace(g, id=uuid4(), terra_spent=self.paid.terra)
        self.assertEqual(resume.finding(view, report), self.proof)
        self.assertEqual(resume.stage(view, report, proposed), self.proof)
        self.assertEqual(data["state"], "unknown")
        for kind in ("action", "reply", "part", "service"):
            extra = SimpleNamespace(
                data=dict(grant=g.id, state="running", owner=view.epoch)
            )
            with self.subTest(kind=kind), patch.dict(items, {kind: {"other": extra}}):
                self.assertIsNone(resume.finding(view, report))
                with self.assertRaises(Rejected):
                    resume.stage(view, report, proposed)
        for key, value in [
            ("presented", None),
            ("cancel_at", 1),
            ("role", "monolith"),
            ("wire_hash", None),
            ("accounting", "known"),
        ]:
            with self.subTest(key=key), patch.dict(data, {key: value}):
                self.assertIsNone(resume.finding(view, report))
        with self.assertRaises(Rejected):
            resume.stage(view, report, replace(proposed, terra_spent=TERRA_HOLD))
        with self.assertRaises(Rejected):
            resume.stage(view, dict(report, isolate=hashed("other")), proposed)

    def test_never_infer_a_receipt_or_hold_for_other_cases(self):
        u = held({"example": 0})
        r = u["receipt"]
        self.assertTrue(idle_recap(u) and quarantined(u))
        for k, v in [
            ("reason", "other"),
            ("calls", 0),
            ("state", "completed"),
            ("remote_end", True),
            ("harness_end", False),
            ("activity_hash", None),
            ("effort_basis", "unknown"),
            ("provider", "deepseek"),
            ("usage", {}),
            ("retries", 1),
            ("first_ms", 0),
            ("result_hash", hashed("answer")),
            ("protocol", dict(r["protocol"], tail="idle_completed")),
        ]:
            with self.subTest(k=k):
                self.assertFalse(recap_timeout(dict(r, **{k: v})))
        for k, v in [
            ("manifest", {}),
            ("role", "responder"),
            ("role", "monolith"),
            ("role", "notes"),
            ("effort", "max"),
            ("inactivity_ms", 300000),
            ("receive", 256),
            ("retry_of", uuid4()),
            ("accounting", "known"),
            ("quarantine", dict(u["quarantine"], recap=False)),
        ]:
            with self.subTest(k=k):
                self.assertFalse(quarantined(dict(u, **{k: v})))

    def test_immutable_ledger_and_observer_walk(self):
        c, g, obj = self.c, self.prior, self.c.obj
        root = limits.PATH.parent
        path = root / ("v2-" + g.id)
        src = root / ("span-" + self.parent["id"])
        dest = root / ("span-" + obj["id"])
        for d in (path, src, dest):
            d.mkdir(mode=0o700)
        info = dict(
            c.template[1],
            previous=71,
            authority=asdict(g),
            root=uuid4(),
            instance=uuid4(),
            original_guard=obj["guard"],
            start=c.now - 30,
        )
        origin = dict(terms=self.parent, stamp=hashed(self.parent), started=c.now - 40)
        end = dict(
            ok=False,
            reason=resume.PHASE,
            stopped=True,
            automatic_resume=False,
            until=obj["until"],
            blocks=1,
            ended=c.now - 1,
        )
        ticket = dict(
            self.base,
            role="recap",
            effort="high",
            ordinal=1,
            held=None,
            policy=g.fingerprint,
            receive=2048,
            inactivity_ms=63000,
        )
        state = c.report["continuity_digest"]
        mail = dict(
            attempts=0,
            sent=0,
            simulated=0,
            unknown=False,
            fault=False,
            proof=hashed({}),
        )
        summary = dict(
            phase=resume.PHASE,
            started=1,
            ended=1,
            failures=[],
            role=None,
            tools=0,
            mailbox=0,
            inflight=0,
            queued=0,
            unanswered=0,
            computing=False,
            epoch=29,
            grant=g.id,
        )
        frame = dict(
            root=info["root"],
            grant=g.id,
            proof=[hashed(self.rec)],
            summary=summary,
            mail=mail,
            digest=state,
            epoch=29,
            confirmed_hash=hashed({}),
            report=dict(used=1, pending=[ticket["request"]]),
        )
        seal = dict(
            end,
            generation=72,
            epoch=29,
            digest=state,
            replay_matches=True,
            pending=resume.PENDING,
            reserved=1,
            mail=mail,
            failures=[],
            root=info["root"],
            compatibility=dict(prefix=c.report["prefix"]),
        )
        for name, value in [
            ("grant", info),
            ("reservation-001", ticket),
            ("receipt-001", self.rec),
            ("drained", frame),
            ("sealed", seal),
        ]:
            owner.save(path, name, value)
        owner.save(src, "authority", origin)
        owner.save(src, "closed", end)
        info, frame = owner.receipts(path)
        self.assertTrue(terminal.verify(path, info, frame, seal, self.proof))
        auth = dict(terms=obj, stamp=hashed(obj), started=c.now, terminal=self.proof)
        owner.save(dest, "authority", auth)
        carry = dict(
            info["carry"],
            previous=g.id,
            span=obj["id"],
            authority=hashed(obj),
            inbox_start=c.now,
            isolated_tokens=2 * TERRA_HOLD,
        )
        new = replace(g, id=uuid4(), terra_spent=self.paid.terra)
        child = dict(
            info,
            carry=carry,
            previous=72,
            start=c.now + 1,
            end=c.now + 301,
            previous_digest=state,
            authority=asdict(new),
        )
        self.assertTrue(terminal.linked(path, info, frame, seal, child, auth))
        self.assertFalse(readout.funded_boundary(dest, auth, child, new, info, seal))
        for key, value in [
            ("tools", 1),
            ("unanswered", 1),
            ("queued", 1),
            ("started", 2),
            ("web", 1),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(frame["summary"], {key: value}),
                self.assertRaises(Rejected),
            ):
                terminal.verify(path, info, frame, seal, self.proof)
        with patch.dict(self.proof, recap=False), self.assertRaises(Rejected):
            terminal.verify(path, info, frame, seal, self.proof)


class Native(AsyncCase):
    def test_identical_rollup_skipped_primary_runs_and_no_false_output(self):
        n = self.native
        n.call("recap", n.root, "--context", "--raw-tail", "0")
        for i in range(11):
            n.append("thought", source="monolith", content="test rollup " + str(i))

        async def scenario(j, t, g, p):
            from pisces_h01.continuity.native import Launch

            called = []
            original = Launch.call

            async def intercept(launch, req):
                if req["role"] != "recap":
                    return await original(launch, req)
                called.append("recap")
                prompt = dict(
                    req["prompt"],
                    max_output=min(
                        req["prompt"]["max_output"], g.grant.ordinary_receive
                    ),
                )
                prior = held(prompt)
                actual = j.items

                def records(kind):
                    items = actual(kind)
                    return (
                        dict(items, old=SimpleNamespace(data=prior))
                        if kind == "unit"
                        else items
                    )

                with patch.object(j, "items", records):
                    return await original(launch, req)

            async def compose(packet, activity, q):
                called.append(packet.envelope["role"])
                return bash("FINAL='continued'")

            p.respond = compose
            with patch.object(Launch, "call", intercept):
                async with Host(g, n) as host:
                    result = await host.step(t)
                    self.assertEqual(result.finish, "local_final", result)
                    self.assertEqual(called, ["recap", "monolith"])
                    self.assertEqual(len(p.calls), 1)
                    self.assertEqual(len(result.units), 1)
                    self.assertEqual(result.errors, [])
                    rollups = n.log.parent / "rollups"
                    self.assertFalse(list(rollups.glob("t1/*.json")))
                    self.assertFalse((rollups / ".lock").exists())

        self.drive(scenario, options={"workspace": True})
