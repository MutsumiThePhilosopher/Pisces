from dataclasses import replace
import unittest

from pisces_h01.continuity.cognition_motivation import MotivationState, Resources, settle

from .contracts import Belief, Observation, Snapshot
from .gaps import Explanation, candidate_explanations, gap_id, native_nominations, propose_gaps


def o(ref="r1", key="a", value="v1", **kwargs):
    fields = dict(ref=ref, subject="S", scope="care", at=1, key=key, value=value)
    fields.update(kwargs)
    return Observation(**fields)


def b(key="a", value="v1", status="known", refs=("r1",), **kwargs):
    fields = dict(subject="S", scope="care", key=key, value=value, status=status,
                  evidence_refs=refs, confidence=1.0, observed_at=1)
    fields.update(kwargs)
    return Belief(**fields)


def s(beliefs=(), events=(), now=10):
    return Snapshot("S", "care", now, tuple(beliefs), tuple(events))


def conflict():
    return s((b(value=None, status="conflict", refs=("r1", "r2")),),
             (o(), o("r2", value="v2")))


class C02GapTests(unittest.TestCase):
    def test_stable_and_missing_and_silence(self):
        self.assertEqual(propose_gaps(s()), ())
        self.assertEqual(propose_gaps(s((b(),), (o(),))), ())
        self.assertEqual(propose_gaps(s((b(),), (o(),), 100000)), ())

    def test_conflict_uses_native_equal_prior_entropy(self):
        snap = conflict()
        gap, = propose_gaps(snap)
        self.assertEqual(gap.reason, "conflicting_evidence")
        self.assertEqual(gap.evidence_refs, ("r1", "r2"))
        self.assertEqual(gap.alternatives, ("v1", "v2"))
        self.assertEqual(gap.information_value, 1.0)
        self.assertEqual(gap.id, gap_id("S", "care", "a"))

    def test_confidence_and_duplicate_values_cannot_multiply_prior(self):
        a = conflict()
        z = replace(a.visible_events[0], confidence=.25)
        a = replace(a, visible_events=(z, a.visible_events[1]))
        old, = propose_gaps(a)
        self.assertLess(old.information_value, 1.0)
        duplicate = replace(z, ref="r3")
        new = replace(a, beliefs=(replace(a.beliefs[0], evidence_refs=("r1","r2","r3")),),
                      visible_events=(*a.visible_events, duplicate))
        self.assertEqual(propose_gaps(new)[0].information_value, old.information_value)

    def test_unknown_expiry_not_assumed_positive_value(self):
        snap = s((b(value=None, status="unknown"), b("x", "older", "stale", ("r2",), valid_until=2)),
                 (o(value=None), o("r2","x","older", valid_until=2)))
        gaps = propose_gaps(snap)
        self.assertEqual({g.reason for g in gaps}, {"explicit_unknown", "expired_evidence"})
        self.assertTrue(all(g.information_value == 0 and not g.alternatives for g in gaps))
        self.assertTrue(all(g.evidence_refs for g in gaps))

    def test_contradiction_no_longer_present(self):
        self.assertEqual(propose_gaps(s((b(value=None,status="conflict"),), (o(),))), ())
        a = conflict()
        self.assertEqual(propose_gaps(replace(a, beliefs=(b(value="v2", refs=("r2",)),))), ())
        # Expired evidence no longer competes as a current hypothesis.
        self.assertEqual(propose_gaps(replace(a, visible_events=(replace(o(),valid_until=2), o("r2",value="v2")))), ())

    def test_rejected_stable_across_new_evidence(self):
        snap = conflict()
        gap, = propose_gaps(snap)
        newer = replace(snap, visible_events=(o(),o("r2",value="v3")),
                        now=20)
        self.assertEqual(propose_gaps(newer)[0].id, gap.id)
        self.assertEqual(propose_gaps(newer, rejected={gap.id}), ())
        self.assertEqual(propose_gaps(snap, rejected={"a"}), ())
        self.assertNotEqual(gap_id("S2","care","a"), gap.id)
        self.assertNotEqual(gap_id("S","other","a"), gap.id)

    def test_authority_scope_time_and_revocation_fail_closed(self):
        snap = conflict()
        for bad in [replace(o("r2",value="v2"), subject="OTHER"),
                    replace(o("r2",value="v2"), scope="outside"),
                    replace(o("r2",value="v2"), at=100),
                    replace(o("r2",value="v2"), key="other"),
                    replace(o("r2",value="v2"), kind="retract")]:
            with self.subTest(bad=bad):
                self.assertEqual(propose_gaps(replace(snap, visible_events=(o(),bad))), ())
        self.assertEqual(propose_gaps(replace(snap, visible_events=(o(),))), ())
        self.assertEqual(propose_gaps(replace(snap, visible_events=(*snap.visible_events,replace(o(),value="contradiction")))), ())

    def test_dedupe_and_cap_deterministic(self):
        snap = conflict()
        self.assertEqual(propose_gaps(replace(snap, beliefs=(*snap.beliefs,*snap.beliefs))), propose_gaps(snap))
        self.assertEqual(propose_gaps(snap,max_candidates=0), ())
        with self.assertRaises(ValueError):
            propose_gaps(snap,max_candidates=-1)

    def test_native_nomination_reuses_resources_budget_and_cooldown(self):
        snap = conflict()
        gap, = propose_gaps(snap)
        state = MotivationState()
        r = Resources("care",10,2,0,frozenset({"r1","r2"}))
        nom, = native_nominations(snap,gap,resources=r,motivation=state,thread="current",cost=1)
        self.assertEqual(nom.kind,"probe")
        self.assertEqual(nom.information_gain,1.0)
        for bad in [replace(r,authorized_refs=frozenset({"r1"})),replace(r,available=.2),
                    replace(r,idle=False), replace(r,interrupted=True), replace(r,scope="outside"),
                    replace(r,now=12)]:
            with self.subTest(resources=bad):
                self.assertEqual(native_nominations(snap,gap,resources=bad,motivation=state,thread="current",cost=1)[0].kind,"noop")
        state = settle(state,nom,10,"unchanged")
        self.assertEqual(native_nominations(snap,gap,resources=r,motivation=state,thread="current",cost=1)[0].kind,"noop")

    def test_native_refuses_resolved_stale_gap(self):
        delta = conflict()
        candidate, = propose_gaps(delta)
        resolved = replace(delta, beliefs=(b(refs=("r1",)),))
        resources=Resources("care",10,1,0,frozenset({"r1","r2"}))
        self.assertEqual(native_nominations(resolved,candidate,resources=resources,
                                           motivation=MotivationState(),thread="current",cost=0)[0].kind,"noop")

    def test_no_gap_for_unattributed_or_zero_confidence_unknown(self):
        from .world import project
        for event in (
            o(value=None,source="third_party"),
            o(value=None,confidence=0),
            o(value="unsupported",confidence=0),
            o(value="old",source="third_party",valid_until=2),
        ):
            with self.subTest(event=event):
                self.assertEqual(propose_gaps(project((event,),subject="S",scope="care",now=10)),())
        self.assertEqual(len(propose_gaps(project((o(value=None),),subject="S",scope="care",now=10))),1)

    def test_real_c01_projection_and_revocation(self):
        from .world import project

        events = (
            o("r1", "x", "v1"),
            o("r2", "z", "old", valid_until=3),
            o("r3", "x", "v2", at=2),
            o("r4", "y", None, at=2),
        )
        snap = project(events, subject="S", scope="care", now=10)
        self.assertEqual({g.key:g.reason for g in propose_gaps(snap)}, {
            "x":"conflicting_evidence", "y":"explicit_unknown", "z":"expired_evidence"})
        changed = (*events, o("revoke", "x", None, at=3, kind="revoke"))
        snap = project(changed, subject="S", scope="care", now=10)
        self.assertFalse(any(g.key == "x" for g in propose_gaps(snap)))

    def test_free_generation_seam_is_grounded_bounded_and_not_evaluated(self):
        snap = conflict()
        snap = replace(snap, beliefs=(*snap.beliefs,b(key="other",refs=("r3",))),
                       visible_events=(*snap.visible_events,o("r3","other","not needed")))
        gap, = propose_gaps(snap)
        calls = []
        def generator(narrow, passed_gap):
            calls.append((narrow,passed_gap))
            proposal = Explanation("Another possible interpretation", ("r1","r2"), "Read existing receipts")
            return iter((Explanation("Out of scope",("r3",),"unknown"), proposal, proposal))
        found, = candidate_explanations(snap,gap,generator)
        self.assertEqual(found.description,"Another possible interpretation")
        self.assertEqual({x.ref for x in calls[0][0].visible_events},{"r1","r2"})
        self.assertEqual(len(calls[0][0].beliefs),1)
        self.assertEqual(candidate_explanations(snap,gap,generator,rejected={gap.id}), ())
        self.assertEqual(len(calls),1)

if __name__ == "__main__":
    unittest.main()
