"""C02.3 source/provenance, distinction and non-interference unit diagnostics."""
from dataclasses import replace
from unittest.mock import patch
import unittest

from .contracts import Case, Episode
from .counterfactual import assess, propose
from . import counterfactual
from .partition import predict, train


def episode(ref, facts, outcome, *, scope="s", goal="g"):
    return Episode(ref, scope, tuple(sorted(facts.items())), goal, outcome)


def case(facts, *, scope="s", goal="g", refs=("cur",)):
    return Case(scope, tuple(sorted(facts.items())), goal, refs)


def rows(with_nuisance=False):
    for i in range(12):
        for yes in (False, True):
            b = f"b{i}"
            a = b if yes else f"other{i}"
            facts = {"a": a, "b": b}
            if with_nuisance:
                facts["nuisance"] = f"v{i}-{yes}"
            yield episode(f"r{i}-{yes}", facts, yes)


class CounterfactualTest(unittest.TestCase):
    def test_novel_object_transfer_is_hypothetical_not_observation(self):
        history = tuple(rows())
        model = train(history, "s")
        c = case({"b": "novel-b"})
        self.assertEqual(predict(model, c).status, "unknown")
        result = assess(model, c)
        self.assertEqual(result.reason, "hypothetical_distinguishing_pair")
        q, = result.inquiries
        self.assertEqual((q.key, q.kind), ("a", "hypothetical"))
        self.assertEqual(set(q.predictions), {"obstacle", "clear"})
        self.assertIn("novel-b", q.values)
        admitted = {e.ref for e in history} | {"cur"}
        vocab = {dict(e.facts)["a"] for e in history} | {"novel-b"}
        self.assertTrue(set(q.values) <= vocab)
        self.assertTrue(set(q.evidence_refs) <= admitted)
        self.assertTrue(all(set(rs) <= set(q.evidence_refs) and rs for rs in q.value_refs))
        self.assertEqual(q.predictions[q.values.index("novel-b")], "obstacle")
        self.assertEqual(c.facts, (("b", "novel-b"),))
        self.assertEqual(predict(model, c).status, "unknown")

    def test_historical_pair_prioritized_and_cited(self):
        model = train(rows(), "s")
        result = assess(model, case({"b": "b3"}))
        self.assertEqual(result.reason, "historical_completion_pair")
        q, = result.inquiries
        self.assertEqual((q.key, q.kind), ("a", "historical"))
        self.assertEqual(set(q.values), {"b3", "other3"})
        self.assertIn("r3-True", q.evidence_refs)
        self.assertIn("r3-False", q.evidence_refs)

    def test_identical_actual_case_evidence_for_both_hypotheses(self):
        model = train(rows(), "s")
        c = case({"b": "novel-b"}, refs=("cur-a", "cur-b"))
        with patch.object(counterfactual, "predict", wraps=predict) as wrapped:
            q, = propose(model, c)
            seen = [call.args[1] for call in wrapped.call_args_list]
        self.assertIn(q.kind, ("historical", "hypothetical"))
        self.assertGreaterEqual(len(seen), 3)
        self.assertEqual(seen[0], c)
        for altered in seen[1:]:
            self.assertEqual((altered.scope, altered.goal, altered.evidence_refs),
                             (c.scope, c.goal, c.evidence_refs))
            self.assertEqual(dict(altered.facts)["b"], "novel-b")
            self.assertEqual(set(dict(altered.facts)), {"a", "b"})

    def test_irrelevant_missing_field_not_requested(self):
        m = train(rows(with_nuisance=True), "s")
        self.assertEqual(predict(m, case({"a":"b1", "b":"b1"})).status, "unknown")
        result = assess(m, case({"a":"b1", "b":"b1"}))
        self.assertEqual(result.reason, "no_learned_transferable_comparison")
        self.assertEqual(result.inquiries, ())

    def test_no_transferable_constant_model_even_if_history_matches(self):
        history = [episode(f"{i}-{a}", {"a":a,"b":f"v{i}"}, a == "x")
                   for i in range(12) for a in ("x", "z")]
        m = train(history, "s")
        self.assertEqual(m.goals[0].status, "fitted")
        self.assertEqual(assess(m, case({"b":"v1"})).reason, "no_learned_transferable_comparison")

    def test_multi_missing_and_complete_no_inquiry(self):
        m = train(rows(), "s")
        self.assertEqual(assess(m, case({})).reason, "not_exactly_one_missing_field")
        self.assertEqual(propose(m, case({"a":"b1", "b":"b1"})), ())

    def test_wrong_scope_goal_no_evidence_no_exchange(self):
        m = train(rows(), "s")
        for c in (case({"b":"b1"}, scope="other"), case({"b":"b1"}, goal=None),
                  case({"b":"b1"}, goal="other"), case({"b":"b1"}, refs=())):
            self.assertEqual(propose(m, c), ())

    def test_two_way_missing_learned_relation(self):
        m = train(rows(), "s")
        q, = propose(m, case({"a": "novel-a"}))
        self.assertEqual((q.key, q.kind), ("b", "hypothetical"))
        self.assertIn("novel-a", q.values)
        self.assertEqual(q.predictions[q.values.index("novel-a")], "obstacle")

    def test_no_opposing_output_when_other_relation_decides_outcome(self):
        history = []
        for pa in (False, True):
            for pb in (False, True):
                for i in range(12):
                    ref = f"{pa}-{pb}-{i}"
                    a, b = ref + "a", ref + "b"
                    facts = {"a":a, "b":a if pa else a+"!", "c":b, "d":b if pb else b+"!"}
                    history.append(episode(ref, facts, pa and pb))
        m = train(history, "s")
        self.assertEqual(m.goals[0].status, "fitted")
        c = case({"b":"new-b", "c":"new-c", "d":"new-different"})
        result = assess(m, c)
        self.assertEqual(result.reason, "no_opposed_transferable_predictions")
        # If the other relation is satisfied instead, the missing relation
        # becomes genuinely useful to distinguish within the same model.
        q, = propose(m, case({"b":"new-b", "c":"new-c", "d":"new-c"}))
        self.assertEqual(set(q.predictions), {"obstacle", "clear"})

    def test_no_prior_model_no_inquiry(self):
        history = tuple(r for r in rows() if r.outcome)
        m = train(history, "s")
        self.assertEqual(propose(m, case({"b":"new"})), ())

    def test_unobserved_hidden_rule_change_not_recoverable(self):
        history = tuple(rows())
        m = train(history, "s")
        c = case({"b":"new"})
        old_rule_prediction = propose(m, c)
        # Hidden state could now invert all labels. It is deliberately not an
        # argument to propose; identical visible input cannot distinguish it.
        hidden_rule_flipped = propose(m, replace(c))
        self.assertEqual(old_rule_prediction, hidden_rule_flipped)


if __name__ == "__main__":
    unittest.main()
