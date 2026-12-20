import unittest

from pisces_h01.continuity.coalition import shadow_coalitions


def row(ident, kind, source, score=1.0, reason="selected"):
    return dict(id=ident, kind=kind, source=source, score=score, reason=reason)


class CoalitionTest(unittest.TestCase):
    def test_exact_evidence_and_distinct_kinds(self):
        candidates = [row("a", "episode", "proof"), row("b", "belief", "proof"),
                      row("c", "episode", "proof", reason="capacity"),
                      row("d", "memory", "different", 2)]
        out = shadow_coalitions(candidates)
        self.assertEqual(["a", "b", "c", "d"], out["baseline"])
        self.assertEqual([["a", "b"], ["b", "c"]], [v["ids"] for v in out["proposals"]])
        self.assertEqual(1.125, out["proposals"][0]["score"])

    def test_excludes_root_and_blocked(self):
        candidates = [row("a", "episode", "root"), row("b", "belief", "root"),
                      row("s", "belief", "proof", 100, reason="sensitive"),
                      row("c", "episode", "proof"), row("d", "forecast", "proof")]
        out = shadow_coalitions(candidates, exclude_refs=["root"])
        self.assertEqual([dict(ids=["c", "d"], score=1.25, link="same_source")], out["proposals"])
        self.assertNotIn("s", out["baseline"])

    def test_preserves_input_and_bounds_output(self):
        candidates = [row(str(i), str(i % 2), "common") for i in range(90)]
        original = [x.copy() for x in candidates]
        out = shadow_coalitions(candidates, width=8)
        self.assertLessEqual(len(out["proposals"]), 8)
        self.assertEqual(original, candidates)
        self.assertEqual(out, shadow_coalitions(candidates, width=8))
        with self.assertRaises(ValueError):
            shadow_coalitions(candidates, width=65)

    def test_source_bonus_does_not_link_candidates_across_scopes(self):
        from pisces_h01.continuity.coalition import source_bonuses
        old = dict(row("a", "episode", "proof"), scope=("public",))
        private = dict(row("b", "recap", "proof"), scope=("paired",))
        self.assertEqual({}, source_bonuses([old, private]))
        other = dict(row("c", "recap", "proof"), scope=("public",))
        self.assertEqual({"a":.25,"c":.25}, source_bonuses([old, private, other]))
