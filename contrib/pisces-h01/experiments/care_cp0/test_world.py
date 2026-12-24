"""C01 replay and authority semantics; synthetic records only, stdlib."""

from dataclasses import asdict, replace
import json
import subprocess
import sys
import unittest

from .contracts import Observation, Snapshot
from .world import project


def event(ref, at, key="plan", value="walk", **kw):
    return Observation(ref, kw.pop("subject", "synthetic-person"),
                       kw.pop("scope", "private-test"), at, key, value, **kw)


def read(events, now=10):
    return project(events, subject="synthetic-person", scope="private-test", now=now)


class WorldTest(unittest.TestCase):
    def test_known_and_replay(self):
        rows = [event("a", 1), event("b", 2, confidence=.8)]
        snap = read(rows)
        self.assertEqual(snap, read(iter(rows)))
        self.assertEqual((snap.beliefs[0].status, snap.beliefs[0].value), ("known", "walk"))
        self.assertEqual(snap.beliefs[0].evidence_refs, ("a", "b"))
        self.assertEqual(snap.beliefs[0].observed_at, 2)
        restored = [Observation(**r) for r in json.loads(json.dumps([asdict(e) for e in rows]))]
        self.assertEqual(snap, read(restored))

    def test_before_observation_empty(self):
        self.assertEqual(read([event("a", 2)], now=1),
                         Snapshot("synthetic-person", "private-test", 1, (), ()))

    def test_fresh_process_rebuilds_and_excludes_revoked_material(self):
        rows = [event("a", 1, value="private old"), event("b", 2, value=None, kind="revoke"),
                event("c", 3, value=None, kind="allow"), event("d", 4, value="fresh")]
        program = ("from dataclasses import asdict; import sys, json; "
                   "from experiments.care_cp0.contracts import Observation; "
                   "from experiments.care_cp0.world import project; "
                   "rows=[Observation(**e) for e in json.load(sys.stdin)]; "
                   "print(json.dumps(asdict(project(rows, subject='synthetic-person', "
                   "scope='private-test', now=10)), sort_keys=True))")
        proc = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True,
                              input=json.dumps([asdict(e) for e in rows]), timeout=5, check=True)
        self.assertEqual(json.loads(proc.stdout), json.loads(json.dumps(asdict(read(rows)))))
        self.assertNotIn("private old", proc.stdout)

    def test_no_future_observation_or_control_leaks(self):
        rows = [event("a", 1), event("b", 2, value="rest"),
                event("c", 3, value=None, kind="revoke")]
        self.assertEqual(read(rows, now=1), read(rows[:1], now=1))
        self.assertEqual(read(rows, now=2), read(rows[:2], now=2))
        self.assertFalse(read(rows, now=3).beliefs)

    def test_distinct_subject_scope_noninterference(self):
        own = event("a", 1)
        other = event("a", 100, scope="other", value="SECRET", confidence=float("nan"))
        stranger = event("c", 1, subject="other", value="SECRET2")
        self.assertEqual(read([other, own, stranger]), read([own]))

    def test_duplicate_idempotent_even_after_newer_event(self):
        a, b = event("a", 1), event("b", 2, key="interest", value="music")
        self.assertEqual(read([a, b, a]), read([a, b]))

    def test_duplicate_conflict_closed(self):
        with self.assertRaisesRegex(ValueError, "conflicting observation"):
            read([event("a", 1), event("a", 1, value="rest")])

    def test_backdating_failed_and_future_prefix_safe(self):
        rows = [event("a", 1), event("f", 5), event("b", 3, value="secret")]
        self.assertEqual(read(rows, now=3), read(rows[:1], now=3))
        with self.assertRaisesRegex(ValueError, "retroactive"):
            read(rows, now=6)

    def test_conflict_is_not_last_write(self):
        snap = read([event("a", 1), event("b", 2, value="rest", confidence=.6)])
        b = snap.beliefs[0]
        self.assertEqual((b.status, b.value, b.evidence_refs, b.confidence),
                         ("conflict", None, ("a", "b"), .6))

    def test_explicit_revision_and_older_history(self):
        rows = [event("a", 1), event("b", 2, value="rest", kind="revise", target_ref="a")]
        snap = read(rows)
        self.assertEqual((snap.beliefs[0].status, snap.beliefs[0].value), ("known", "rest"))
        self.assertEqual(snap.beliefs[0].evidence_refs, ("b",))
        self.assertEqual(tuple(e.ref for e in snap.visible_events), ("a", "b"))

    def test_concurrent_stale_revision_rejected(self):
        rows = [event("a", 1), event("b", 2, value="run", kind="revise", target_ref="a"),
                event("c", 3, value="rest", kind="revise", target_ref="a")]
        with self.assertRaisesRegex(ValueError, "superseded"):
            read(rows)

    def test_unknown_does_not_invent(self):
        snap = read([event("a", 1, value=None)])
        self.assertEqual((snap.beliefs[0].status, snap.beliefs[0].value, snap.beliefs[0].evidence_refs),
                         ("unknown", None, ("a",)))
        self.assertEqual(snap.visible_events[0].ref, "a")

    def test_revision_to_unknown(self):
        snap = read([event("a", 1), event("b", 2, value=None, kind="revise", target_ref="a")])
        self.assertEqual((snap.beliefs[0].status, snap.beliefs[0].value), ("unknown", None))

    def test_expiry_exclusive_stale_ref_retained(self):
        a = event("a", 1, valid_until=3)
        self.assertEqual(read([a], now=2).beliefs[0].status, "known")
        b = read([a], now=3).beliefs[0]
        self.assertEqual((b.status, b.value, b.evidence_refs, b.valid_until), ("stale", None, ("a",), 3))

    def test_expired_conflict_does_not_poison_current(self):
        rows = [event("a", 1, valid_until=3), event("b", 2, value="rest")]
        self.assertEqual(read(rows, now=2).beliefs[0].status, "conflict")
        self.assertEqual((read(rows, now=3).beliefs[0].status, read(rows, now=3).beliefs[0].value),
                         ("known", "rest"))

    def test_attributed_and_model_not_promoted(self):
        for source in ("report", "model", "inferred", "third_party"):
            with self.subTest(source=source):
                b = read([event("a", 1, source=source)]).beliefs[0]
                self.assertEqual((b.status, b.value), ("attributed", None))
                b = read([event("b", 1), event("a", 2, source=source, value="rest")]).beliefs[0]
                self.assertEqual((b.status, b.value, b.evidence_refs), ("known", "walk", ("b",)))

    def test_zero_confidence_not_authoritative(self):
        b = read([event("a", 1, confidence=0)]).beliefs[0]
        self.assertEqual((b.status, b.value), ("unknown", None))

    def test_retraction_cascades_and_no_stale_resurrection(self):
        a = event("a", 1)
        b = event("b", 2, value="rest", kind="revise", target_ref="a")
        c = event("c", 3, value="run", kind="revise", target_ref="b")
        d = event("d", 4, value=None, kind="retract", target_ref="a")
        self.assertEqual(read([a, b, c, d]).visible_events, ())
        self.assertEqual(read([a, b, c, d]).beliefs, ())
        # If only a correction is withdrawn, don't silently revive its old claim.
        d2 = replace(d, target_ref="b")
        self.assertEqual(read([a, b, c, d2]).beliefs, ())
        self.assertEqual(tuple(e.ref for e in read([a, b, c, d2]).visible_events), ("a",))

    def test_permission_revoke_and_reallow_new_only(self):
        a = event("a", 1, value="private fact")
        revoke = event("b", 2, value=None, kind="revoke")
        blocked = event("c", 3, value="blocked material")
        allow = event("d", 4, value=None, kind="allow")
        fresh = event("e", 5, value="authorized fresh")
        snap = read([a, revoke, blocked, allow])
        self.assertEqual((snap.beliefs, snap.visible_events), ((), ()))
        snap = read([a, revoke, blocked, allow, fresh])
        self.assertEqual(tuple(e.ref for e in snap.visible_events), ("e",))
        self.assertEqual(snap.beliefs[0].value, "authorized fresh")
        self.assertNotIn("private fact", json.dumps(asdict(snap)))
        self.assertNotIn("blocked material", json.dumps(asdict(snap)))

    def test_targeted_revocation_preserves_independent_support(self):
        a = event("a", 1)
        b = event("b", 2)
        c = event("c", 3, value=None, kind="revoke", target_ref="a")
        snap = read([a, b, c])
        self.assertEqual(tuple(e.ref for e in snap.visible_events), ("b",))
        self.assertEqual(snap.beliefs[0].evidence_refs, ("b",))

    def test_untrusted_source_cannot_control_permissions(self):
        for kind in ("allow", "revoke"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "owner"):
                read([event("a", 1), event("b", 2, value=None, kind=kind, source="model")])

    def test_untrusted_source_cannot_revise_or_retract_user_claim(self):
        for kind, value in (("revise", "run"), ("retract", None)):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "another source"):
                read([event("a", 1), event("b", 2, value=value, kind=kind, source="model", target_ref="a")])

    def test_no_cross_key_or_foreign_target(self):
        with self.assertRaisesRegex(ValueError, "invalid evidence target"):
            read([event("a", 1, key="other"), event("b", 2, kind="revise", target_ref="a")])
        with self.assertRaisesRegex(ValueError, "invalid evidence target"):
            read([event("a", 1, scope="another"), event("b", 2, kind="revise", target_ref="a")])

    def test_input_validation(self):
        for bad in (event("a", 1, confidence=float("nan")), event("a", 1, confidence=True),
                    event("a", 1, valid_until=1), event("a", 1, kind="arbitrary"),
                    event("a", 1, kind="observe", target_ref="x"),
                    event("a", 1, kind="revoke", value="secret"),
                    event("a", 1, kind="revise")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read([bad])


if __name__ == "__main__":
    unittest.main()
