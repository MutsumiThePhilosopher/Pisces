"""Offline reproduction of a single interrupted optional recap after five actions."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import test_idle_recap as prior
from continuity_fixture import AsyncCase
from test_managed_native import bash

from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity import ledger
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.native import Host, Launch
from pisces_h01.continuity.policy import TERRA_HOLD
from sandbox import period_resume as resume


def reviewed(case, grant):
    u = prior.held({"synthetic": "rollup"})
    r = u["receipt"]
    u.update(
        grant=grant,
        epoch=31,
        reserved_at=1,
        presented=2,
        ended_at=3,
        state="unknown",
        wire_hash=hashed("wire"),
    )
    u.pop("quarantine")
    r.update(grant=grant, epoch=31, reason="provider_internal_retry", retries=1)
    receipt = hashed(r)
    state = hashed("replay")
    proof = resume.evidence(
        73, state, grant, 31, u["request"], receipt, hashed({}), 0, recap=True
    )
    anchor = hashed([73, state, grant, 31, receipt])
    for mod, key, value in (
        (ledger, "RETRY_RECEIPT", receipt),
        (ledger, "RETRY_PROOF", hashed(proof)),
        (resume, "RETRY_PROOF", hashed(proof)),
        (resume, "RETRY_ANCHOR", anchor),
    ):
        case.enterContext(patch.object(mod, key, value))
    return u, proof


class Recovery(unittest.TestCase):
    def setUp(self):
        fx = prior.Reviewed()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.fx = fx
        g = self.g = fx.prior
        last, self.proof = reviewed(self, g.id)

        def main():
            return {
                "request": uuid4(),
                "role": "monolith",
                "provider": "deepseek",
                "grant": g.id,
                "state": "completed",
                "accounting": "known",
                "receipt": {"calls": 1},
            }

        good = [main() for _ in range(5)]
        withdrawn = dict(
            main(),
            state="rejected",
            accounting="withdrawn",
            receipt={"calls": 0, "reason": "changed_before_send"},
        )
        units = self.units = [*good, withdrawn, last]
        actions = self.actions = [
            {
                "request": u["request"],
                "grant": g.id,
                "role": "monolith",
                "result": {"code": 0},
                "state": "finished",
            }
            for u in good
        ]
        items = self.items = {
            "unit": {u["request"]: SimpleNamespace(data=u) for u in units},
            "action": {uuid4(): SimpleNamespace(data=a) for a in actions},
        }
        self.view = SimpleNamespace(
            grant=g.id, epoch=31, items=lambda k: items.get(k, {})
        )
        self.report = dict(
            fx.c.report,
            generation=73,
            epoch=31,
            continuity_digest=self.proof["state"],
            terminal_review=self.proof,
            isolate=hashed(self.proof),
            confirmed_hash=hashed({}),
            proofs=[hashed(u["receipt"]) for u in units],
        )

    def test_exact_interruption_isolated_without_new_receipt(self):
        p = self.proof
        new = replace(self.g, id=uuid4(), terra_spent=3 * TERRA_HOLD)
        self.assertEqual(resume.finding(self.view, self.report), p)
        self.assertEqual(resume.stage(self.view, self.report, new), p)
        with self.assertRaises(Rejected):
            resume.stage(
                self.view, self.report, replace(new, terra_spent=3 * TERRA_HOLD - 1)
            )
        u = self.units[-1]
        self.assertEqual(u["state"], "unknown")
        held = dict(u, state="quarantined", quarantine=p)
        self.assertFalse(ledger.idle_recap(held))
        self.assertTrue(ledger.quarantined(held))
        self.assertIsNone(held["receipt"]["usage"])
        self.assertFalse(ledger.quarantined(dict(held, quarantine=dict(p, epoch=30))))
        self.assertFalse(
            ledger.quarantined(
                dict(held, quarantine=dict(p, evidence=hashed("altered")))
            )
        )
        self.assertFalse(ledger.quarantined(dict(held, role="responder")))
        self.assertFalse(ledger.quarantined(dict(held, cancel_at=3)))
        for name, value in (
            ("retries", 2),
            ("reason", "idle_timeout"),
            ("first_ms", 1),
            ("usage", {}),
            ("calls", 1),
            ("remote_end", True),
            ("request", uuid4()),
            ("state", "completed"),
        ):
            with self.subTest(name=name):
                rec = dict(u["receipt"], **{name: value})
                self.assertFalse(ledger.retry_notice(rec))

    def test_every_prior_action_and_accounting_must_reconcile(self):
        bad = [
            (self.actions[0], "pending", True),
            (self.actions[1], "partial", True),
            (self.actions[2], "state", "failed"),
            (self.actions[3], "result", None),
            (self.actions[4], "request", self.units[-1]["request"]),
            (self.units[0], "accounting", "unknown"),
            (self.units[1], "role", "responder"),
            (self.units[5], "presented", 10),
            (self.units[5], "accounting", "known"),
            (self.units[-1], "retry_of", uuid4()),
            (self.units[-1], "cancel_at", 2),
            (self.report, "generation", 74),
            (self.report, "continuity_digest", hashed("new")),
            (self.report, "confirmed_hash", hashed({"extra": "sent"})),
            (self.report, "proofs", self.report["proofs"][1:]),
        ]
        for d, key, value in bad:
            with self.subTest(field=key), patch.dict(d, {key: value}):
                self.assertIsNone(resume.finding(self.view, self.report))
        for kind in ("reply", "part", "service"):
            extra = SimpleNamespace(
                data={
                    "grant": self.g.id,
                    "state": "sent" if kind != "service" else "running",
                    "owner": 31,
                }
            )
            with (
                self.subTest(kind=kind),
                patch.dict(self.items, {kind: {"extra": extra}}),
            ):
                self.assertIsNone(resume.finding(self.view, self.report))

    def test_only_bound_parent_and_same_terms(self):
        parent = self.fx.c.obj
        child = dict(
            parent,
            generation=73,
            reviewed=hashed(self.proof),
            predecessor_span=parent["id"],
            previous=self.g.id,
            id=uuid4(),
            terra_spent=parent["terra_spent"] + TERRA_HOLD,
        )
        with patch.object(resume, "RETRY_PARENT", hashed(parent)):
            self.assertTrue(resume.inherited(child, parent, self.fx.c.now))
            self.assertFalse(
                resume.inherited(child, dict(parent, id=uuid4()), self.fx.c.now)
            )
            for k, v in (
                ("generation", 74),
                ("reviewed", hashed("other")),
                ("reading", None),
                ("until", child["until"] + 2),
                ("terra_spent", child["terra_spent"] - 1),
            ):
                with self.subTest(k=k):
                    self.assertFalse(
                        resume.inherited(dict(child, **{k: v}), parent, self.fx.c.now)
                    )


class OptionalRecap(AsyncCase):
    def test_distinct_rollup_skipped_in_paired_window_primary_still_runs(self):
        n = self.native
        n.call("recap", n.root, "--context", "--raw-tail", "0")
        for i in range(11):
            n.append("thought", source="monolith", content="offline trial " + str(i))

        async def trial(j, t, g, provider):
            old = prior.held({"old": 1})
            retry, proof = reviewed(self, uuid4())
            retry.update(state="quarantined", quarantine=proof)
            called = []
            original = Launch.call

            async def intercept(launch, req):
                if req["role"] != "recap":
                    return await original(launch, req)
                called.append("recap")
                actual = j.items

                def with_holds(kind):
                    result = actual(kind)
                    if kind == "unit":
                        return dict(
                            result,
                            first=SimpleNamespace(data=old),
                            second=SimpleNamespace(data=retry),
                        )
                    return result

                with patch.object(j, "items", with_holds):
                    return await original(launch, req)

            async def compose(packet, activity, q):
                called.append(packet.envelope["role"])
                return bash("FINAL='continued'")

            provider.respond = compose
            with (
                patch.object(Launch, "call", intercept),
                patch.object(ledger, "RECAP_UNTIL_MS", g.grant.until_ms),
            ):
                async with Host(g, n) as host:
                    result = await host.step(t)
                    self.assertEqual(result.finish, "local_final", result)
                    self.assertEqual(called, ["recap", "monolith"])
                    self.assertEqual(len(provider.calls), 1)
                    self.assertEqual(len(result.units), 1)
                    self.assertEqual(result.errors, [])
                    rollups = n.log.parent / "rollups"
                    self.assertFalse(list(rollups.glob("t1/*.json")))
                    self.assertFalse((rollups / ".lock").exists())

        self.drive(trial, paired_dm=True, options={"workspace": True})
