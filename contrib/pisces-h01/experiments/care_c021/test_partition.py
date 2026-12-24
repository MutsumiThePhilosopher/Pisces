"""C02.2 unit diagnostics. Independent DEV is run by the evaluator separately."""
from dataclasses import replace
from itertools import product
import unittest

from .contracts import Case, Episode
from .partition import missing_discriminators, predict, train


def episode(ref, facts, obstacle, *, goal="g", scope="s"):
    return Episode(ref, scope, tuple(sorted(facts.items())), goal, obstacle)


def case(facts, *, goal="g", scope="s", refs=("current",)):
    return Case(scope, tuple(sorted(facts.items())), goal, refs)


def interaction(prefix):
    for p, q in product((False, True), repeat=2):
        for rep in range(12):
            label = f"{prefix}-{int(p)}-{int(q)}-{rep}"
            a, b = label + "a", label + "b"
            yield episode(label, {"k0": a, "k1": a if p else a + "!",
                                  "k2": b, "k3": b if q else b + "!"}, p and q)


def discriminator_rows():
    for i in range(12):
        for a in ("x", "z"):
            yield episode(f"{i}-{a}", {"a": a, "b": f"v{i}"}, a == "x")


class PartitionTest(unittest.TestCase):
    def test_joint_relations_generalize_unseen_objects(self):
        m = train(interaction("fit"), "s")
        g = m.goals[0]
        self.assertEqual((g.status, g.width), ("fitted", 2))
        self.assertEqual(g.fit_count + g.validation_count, 48)
        for row in interaction("heldout"):
            p = predict(m, Case("s", row.facts, "g", (row.ref,)))
            self.assertEqual(p.status, "obstacle" if row.outcome else "clear")

    def test_spurious_equally_complete_partitions_abstain(self):
        rows = [episode(f"{a}{i}", {"a": a, "b": b, "id": f"{a}{i}"}, a == "x")
                for a, b in (("x", "y"), ("z", "w")) for i in range(12)]
        m = train(rows, "s")
        self.assertEqual(m.goals[0].width, 1)
        self.assertGreater(len(m.goals[0].partitions), 1)
        p = predict(m, case({"a": "x", "b": "w", "id": "new"}))
        self.assertEqual((p.status, p.reason), ("unknown", "validated_partitions_disagree"))

    def test_missing_even_irrelevant_input_abstains(self):
        m = train(discriminator_rows(), "s")
        for facts in ({"a": "x"}, {"b": "v0"}, {}):
            p = predict(m, case(facts))
            self.assertEqual((p.status, p.reason), ("unknown", "missing_required_input"))
        self.assertEqual(m.goals[0].required_fields, ("a", "b"))

    def test_only_discriminating_field_supported_by_past_completion(self):
        m = train(discriminator_rows(), "s")
        q = missing_discriminators(m, case({"b": "v0"}))
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0].key, "a")
        self.assertEqual(set(q[0].values), {"x", "z"})
        self.assertEqual(set(q[0].predictions), {"obstacle", "clear"})
        self.assertIn("current", q[0].evidence_refs)
        self.assertIn("0-x", q[0].evidence_refs)
        self.assertIn("0-z", q[0].evidence_refs)
        self.assertEqual(missing_discriminators(m, case({"a": "x"})), ())
        self.assertEqual(missing_discriminators(m, case({"b": "novel"})), ())
        self.assertEqual(missing_discriminators(m, case({"b": "v0"}, goal=None)), ())

    def test_distribution_shift_on_unseen_constant_cell_is_ambiguous(self):
        m = train(discriminator_rows(), "s")
        self.assertEqual(predict(m, case({"a": "new-v", "b": "v0"})).status, "unknown")

    def test_duplicate_signatures_do_not_inflate(self):
        rows = tuple(discriminator_rows())
        dup = tuple(replace(r, ref="zz-"+r.ref) for r in rows)
        m, m2 = train(rows, "s"), train((*rows, *dup), "s")
        self.assertEqual(m.goals, m2.goals)
        self.assertEqual(predict(m, case({"a": "x", "b": "v0"})), predict(m2, case({"a": "x", "b": "v0"})))

    def test_underdetermined_one_class_and_nonsettled(self):
        rows = tuple(discriminator_rows())
        m = train([r for r in rows if r.outcome], "s")
        self.assertEqual(m.goals[0].status, "insufficient_split_support")
        m = train([replace(r, outcome=None) for r in rows], "s")
        self.assertFalse(m.goals)

    def test_scope_and_goal_boundary(self):
        rows = tuple(discriminator_rows())
        other = tuple(replace(r, ref=r.ref+"o", scope="other", outcome=not r.outcome) for r in rows)
        self.assertEqual(train(rows, "s"), train((*rows, *other), "s"))
        m = train(rows, "s")
        for c in (case({"a": "x", "b": "v0"}, scope="other"),
                  case({"a": "x", "b": "v0"}, goal="other"), case({"a": "x", "b": "v0"}, refs=())):
            self.assertEqual(predict(m, c).status, "unknown")
            self.assertEqual(missing_discriminators(m, c), ())

    def test_prior_conflict_not_resolved_by_label_guess(self):
        rows = tuple(discriminator_rows())
        row = rows[0]
        m = train((*rows, replace(row, ref="contradiction", outcome=not row.outcome)), "s")
        self.assertEqual(predict(m, Case("s", row.facts, "g", ("current",))).status, "unknown")
        self.assertTrue(m.goals[0].conflicts)

    def test_mixed_training_schema_abstains(self):
        rows = tuple(discriminator_rows())
        m = train((*rows, episode("partial", {"a": "q"}, True)), "s")
        self.assertEqual(m.goals[0].status, "incomplete_training_schema")

    def test_hidden_only_conflict_cannot_be_inferred(self):
        m = train(discriminator_rows(), "s")
        c = case({"a": "x", "b": "novel"})
        p1, p2 = predict(m, c), predict(m, c)
        self.assertEqual(p1, p2)
        self.assertLessEqual(int(p1.status == "obstacle") + int(p2.status == "clear"), 1)

    def test_triple_width_limit(self):
        rows = []
        for truths in product((False, True), repeat=3):
            for rep in range(8):
                ref = str(truths) + str(rep)
                facts = {}
                for i, yes in enumerate(truths):
                    val = ref + str(i)
                    facts[f"k{i*2}"], facts[f"k{i*2+1}"] = val, val if yes else val+"x"
                rows.append(episode(ref, facts, all(truths)))
        m = train(rows, "s")
        self.assertEqual(m.goals[0].status, "no_complete_validated_partition")


if __name__ == "__main__":
    unittest.main()
