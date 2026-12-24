"""Synthetic typed induction diagnostics, separate from benchmark labels."""
from dataclasses import replace
from itertools import product
import unittest

from .contracts import Case, Episode
from .relational import Atom, MIN_SUPPORT, predict, train


SCOPE = "scope-a"
GOAL = "g-opaque"


def ep(ref, facts, outcome, goal=GOAL, scope=SCOPE):
    return Episode(ref, scope, tuple(sorted(facts.items())), goal, outcome)


def case(facts, goal=GOAL, scope=SCOPE, refs=("current-1",)):
    return Case(scope, tuple(sorted(facts.items())), goal, refs)


def interaction(prefix):
    """Different concrete labels each time, no domain-specific feature names."""
    for p in (False, True):
        for q in (False, True):
            for rep in range(5):
                id_ = f"{prefix}-{int(p)}{int(q)}-{rep}"
                x, y = id_ + "-a", id_ + "-c"
                facts = {"k1": x, "k2": x if p else x + "d",
                         "k3": y, "k4": y if q else y + "d"}
                yield ep(id_, facts, p and q)


class RelationalTest(unittest.TestCase):
    def test_heldout_joint_relationship_not_single_case_lookup(self):
        fit = tuple(interaction("fit"))
        model = train(fit, SCOPE)
        self.assertEqual(model.goals[0].status, "fitted")
        self.assertTrue(any(r.outcome and len(r.terms) == 2 for r in model.goals[0].rules))
        for row in interaction("new"):
            pred = predict(model, Case(SCOPE, row.facts, GOAL, (row.ref,)))
            self.assertEqual(pred.status, "obstacle" if row.outcome else "clear")
            self.assertIn(row.ref, pred.refs)
            self.assertTrue(set(pred.refs) - {row.ref} <= {e.ref for e in fit})

    def test_opaque_constant_conjunction(self):
        rows = []
        for x in ("v1", "v2"):
            for y in ("v3", "v4"):
                for k in range(4):
                    id_ = f"{x}-{y}-{k}"
                    rows.append(ep(id_, {"q1": x, "q2": y, "irrelevant": id_}, x == "v2" and y == "v4"))
        model = train(rows, SCOPE)
        self.assertEqual(predict(model, case({"q1": "v2", "q2": "v4", "irrelevant": "new"})).status, "obstacle")
        self.assertEqual(predict(model, case({"q1": "v2", "q2": "v3", "irrelevant": "new"})).status, "clear")

    def test_absent_goal_or_scope_or_evidence_abstain(self):
        m = train(interaction("fit"), SCOPE)
        f = dict(next(interaction("new")).facts)
        for c in (case(f, goal=None), case(f, goal="unknown goal"),
                  case(f, scope="other"), case(f, refs=())):
            self.assertEqual((predict(m, c).status, predict(m, c).score), ("unknown", 0.))
        self.assertEqual(predict(m, case(f, scope="other")).refs, ())

    def test_scope_goal_labels_do_not_cross(self):
        a = tuple(interaction("fit"))
        b = tuple(replace(e, ref=e.ref + "-other", scope="other", outcome=not e.outcome) for e in a)
        c = tuple(replace(e, ref=e.ref + "-newgoal", goal="goal-b", outcome=not e.outcome) for e in a)
        m = train((*a, *b, *c), SCOPE)
        self.assertEqual(train(a, SCOPE), train((*a, *b), SCOPE))
        f = dict(next(e for e in interaction("new") if e.outcome).facts)
        self.assertEqual(predict(m, case(f)).status, "obstacle")
        p = predict(m, case(f, goal="goal-b"))
        self.assertEqual(p.status, "clear")
        self.assertTrue(set(p.refs) - {"current-1"} <= {e.ref for e in c})

    def test_repeated_signature_not_new_support(self):
        rows = [ep(f"p{i}", {"a": "x"}, True) for i in range(10)]
        rows += [ep(f"n{i}", {"a": "y"}, False) for i in range(10)]
        m = train((*rows, *rows), SCOPE)
        self.assertEqual(m.goals[0].signatures, 2)
        self.assertEqual(m.goals[0].positive, 1)
        self.assertEqual(m.goals[0].negative, 1)
        self.assertEqual(predict(m, case({"a": "x"})).status, "unknown")

    def test_unsettled_labels_or_no_goal_do_not_count(self):
        rows = [ep(f"p{i}", {"a": str(i)}, None) for i in range(10)]
        rows += [ep(f"n{i}", {"a": str(i)}, False, goal=None) for i in range(10)]
        m = train(rows, SCOPE)
        self.assertEqual(m.goals, ())
        self.assertEqual(predict(m, case({"a": "x"})).status, "unknown")

    def test_missing_operands_not_inequality(self):
        self.assertFalse(Atom("different", "x", "y").holds({"x": "v"}))
        self.assertFalse(Atom("equal", "x", "y").holds({"x": "v"}))
        m = train(interaction("fit"), SCOPE)
        self.assertEqual(predict(m, case({"k1": "new"})).status, "unknown")

    def test_same_input_opposite_past_outcomes_abstain(self):
        rows = tuple(interaction("fit"))
        fixture = next(e for e in interaction("same") if e.outcome)
        conflict = replace(fixture, ref="opposite", outcome=False)
        m = train((*rows, fixture, conflict), SCOPE)
        pred = predict(m, Case(SCOPE, fixture.facts, GOAL, ("new-case",)))
        self.assertEqual(pred.status, "unknown")
        self.assertEqual(pred.reason, "historical_outcomes_conflict")

    def test_competing_rules_abstain_even_when_one_stronger(self):
        # Fit histories have a correlated pair of constants. Both individual
        # rules are equally admissible but disagree on a new combination.
        rows = []
        for k in range(5):
            rows.append(ep(f"p{k}", {"a": "x", "b": "y", "id": f"p{k}"}, True))
            rows.append(ep(f"n{k}", {"a": "z", "b": "w", "id": f"n{k}"}, False))
        m = train(rows, SCOPE)
        self.assertEqual(predict(m, case({"a": "x", "b": "w", "id": "new"})).reason,
                         "competing_rules_disagree")

    def test_no_unseen_case_outcome_leaks_in_predict(self):
        rows = tuple(interaction("fit"))
        m = train(rows, SCOPE)
        fixture = next(e for e in interaction("new") if e.outcome)
        other = replace(fixture, outcome=False)
        # Hidden evaluator labels differ but the two visible cases coincide.
        cases = [Case(SCOPE, row.facts, GOAL, ("new-case",)) for row in (fixture, other)]
        preds = [predict(m, c) for c in cases]
        self.assertEqual(preds[0], preds[1])
        self.assertEqual(preds[0].status, "obstacle")
        self.assertEqual(sum(p.status == ("obstacle" if r.outcome else "clear")
                             for p, r in zip(preds, (fixture, other))), 1)

    def test_width_two_ceiling_keeps_missing_triple_unsupported(self):
        rows = []
        for truth in product((False, True), repeat=3):
            for i in range(4):
                id_ = str(truth) + str(i)
                facts = {}
                for k, value in enumerate(truth):
                    token = f"{id_}-{k}"
                    facts[f"k{2*k}"] = token
                    facts[f"k{2*k+1}"] = token if value else token + "!"
                rows.append(ep(id_, facts, all(truth)))
        model = train(rows, SCOPE)
        self.assertFalse(any(r.outcome for r in model.goals[0].rules))
        self.assertEqual(predict(model, case({"k0":"a", "k1":"a", "k2":"b", "k3":"b", "k4":"c", "k5":"c"})).status, "unknown")

    def test_capacity_rejects_instead_of_cherry_picking_vocabulary(self):
        rows = [ep(f"x{i}", {f"k{k}":f"v{i}-{k}" for k in range(12)}, i % 2 == 0)
                for i in range(60)]
        model = train(rows, SCOPE)
        self.assertEqual(model.goals[0].status, "capacity_atoms")
        self.assertEqual(model.goals[0].rules, ())

    def test_malformed_training_id_and_fact_keys(self):
        a = ep("a", {"x": "v"}, True)
        with self.assertRaisesRegex(ValueError, "episode id"):
            train([a, replace(a, outcome=False)], SCOPE)
        with self.assertRaisesRegex(ValueError, "duplicate fact"):
            train([replace(a, facts=(("x", "v"), ("x", "w")))], SCOPE)
        with self.assertRaisesRegex(ValueError, "settled outcome"):
            train([replace(a, outcome=1)], SCOPE)

    def test_no_matching_vocabulary(self):
        m = train(interaction("fit"), SCOPE)
        self.assertEqual(predict(m, case({"totally-unknown": "value"})).status, "unknown")

    def test_one_sided_history_not_enough(self):
        rows = tuple(e for e in interaction("fit") if e.outcome)
        m = train(rows, SCOPE)
        self.assertEqual(m.goals[0].status, "insufficient_two_sided_support")
        self.assertEqual(predict(m, case(dict(rows[0].facts))).status, "unknown")

    def test_support_score_not_repeat_inflation(self):
        rows = tuple(interaction("fit"))
        extra = tuple(replace(r, ref="z-" + r.ref) for r in rows)
        m, m2 = train(rows, SCOPE), train((*rows, *extra), SCOPE)
        f = case(dict(next(r for r in interaction("hold") if r.outcome).facts))
        p, p2 = predict(m, f), predict(m2, f)
        self.assertEqual(p, p2)
        self.assertGreaterEqual(p.score, MIN_SUPPORT / (MIN_SUPPORT + MIN_SUPPORT))


if __name__ == "__main__":
    unittest.main()
