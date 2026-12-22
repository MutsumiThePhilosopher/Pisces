"""Cross-version checks for the service and the offline H02/H03 candidate."""
from dataclasses import asdict, replace
import json
import unittest

import test_paired_public as paired
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.policy import Grant
from pisces_h01.continuity.scheduler import Arbiter, Ready
from sandbox import period_epoch


FEATURES = ("shared_mind", "unified_agency", "common_projection",
            "measured_routing", "h02_dynamics", "h02_local_only")


class MergedPolicy(unittest.TestCase):
    def setUp(self):
        fixture = paired.PublicBoundary()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.grant = fixture.grant()
        self.terms = fixture.c.obj

    def test_legacy_focus_retains_turn_counts_and_next_winner(self):
        current = self.grant
        wire = json.loads(canonical(asdict(current)))
        for flag in FEATURES:
            self.assertIs(wire["scheduling"].pop(flag), False)
        restored = Grant.load(wire)
        self.assertEqual(restored.fingerprint, current.fingerprint)
        self.assertEqual((restored.rest_ms, restored.initiative_limit, restored.web_reads),
                         (0, "unlimited", "unlimited"))
        choices = [Ready("work_a"), Ready("work_b")]
        first = Arbiter(current.scheduling)
        for _ in range(5):
            first.commit(first.decide(choices))
        old = dict(first.snapshot(), policy=wire["scheduling"])
        self.assertEqual(old["policy"], Arbiter(restored.scheduling).snapshot()["policy"])
        second = Arbiter(restored.scheduling, old)
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.decide(choices), second.decide(choices))

    def test_enabled_features_always_change_focus_policy(self):
        baseline = self.grant.scheduling
        for changes in (dict(shared_mind=True), dict(shared_mind=True, unified_agency=True),
                        dict(shared_mind=True, common_projection=True), dict(measured_routing=True),
                        dict(h02_dynamics=True), dict(h02_dynamics=True, h02_local_only=True)):
            with self.subTest(changes=changes):
                new = Arbiter(replace(baseline, **changes)).snapshot()["policy"]
                self.assertNotEqual(new, baseline.policy())
                self.assertEqual({name: new[name] for name in changes}, changes)

    def test_explicit_null_or_bool_cannot_take_a_constructor_default(self):
        for value in (None, False, True, 1, "0"):
            wire = json.loads(canonical(asdict(self.grant)))
            wire["rest_ms"] = value
            with self.subTest(value=value), self.assertRaises(Rejected):
                Grant.load(wire)

    def test_no_implicit_h02_or_shared_authority_on_private_service(self):
        grant = self.grant
        for changes in (dict(h02_dynamics=True), dict(h02_dynamics=True, h02_local_only=True),
                        dict(measured_routing=True), dict(common_projection=True, shared_mind=True)):
            with self.subTest(changes=changes), self.assertRaises(Rejected):
                replace(grant, scheduling=replace(grant.scheduling, **changes))
        carry = {k: self.terms[k] for k in ("material", "owl", "target")}
        period_epoch.check_agency(self.terms, carry, grant)
        unified = replace(grant, scheduling=replace(grant.scheduling, shared_mind=True,
                                                   unified_agency=True))
        self.assertNotEqual(grant.fingerprint, unified.fingerprint)
        with self.assertRaisesRegex(Rejected, "agency_authority"):
            period_epoch.check_agency(self.terms, carry, unified)
        with self.assertRaisesRegex(Rejected, "agency_authority"):
            period_epoch.check_agency(self.terms, dict(carry, agency=period_epoch.UNIFIED), grant)
