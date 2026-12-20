import unittest
from pisces_h01.continuity.cognition_attention import Codelet, fanout, select


def card(i, p, refs, q="same", scope=("project",)):
    return dict(id=i, kind="observation", refs=refs, scope=scope, priority=p, question=q, body=i)


class AttentionTest(unittest.TestCase):
    def test_duplicate_and_atomic_group(self):
        rows = [card("a", 3, ["r"]), card("b", 2, ["r"]), card("c", 1, ["s"])]
        def choose(n):
            return select({}, rows, trusted_refs={"r", "s"}, slots=n, bytes_budget=999)
        self.assertEqual({"a": "selected", "b": "same_evidence", "c": "selected"},
                         choose(2)["decisions"])
        self.assertEqual({"a": "capacity", "b": "same_evidence", "c": "capacity"},
                         choose(1)["decisions"])

    def test_scope_and_read_only_projection(self):
        rows = [card("a", 3, ["r"]), card("b", 2, ["r"], scope=("private",)),
                card("c", 1, ["missing"])]
        proposals = Codelet("observer", frozenset({"observation"})).propose(rows, {"r"})
        self.assertEqual(["a", "b"], [r["id"] for r in proposals])
        result = select({}, rows, trusted_refs={"r"}, slots=2, bytes_budget=999)
        self.assertEqual("ineligible", result["decisions"]["c"])
        plan = fanout(result, {"reader": {"project"}, "none": set()})
        self.assertEqual("a", plan["reader"][0]["cards"][0]["id"])
        self.assertFalse(plan["none"])
        plan["reader"][0]["cards"][0]["body"] = "changed"
        self.assertEqual("a", rows[0]["body"])

    def test_loser_waiting_age_and_byte_budget(self):
        rows = [card("a", 1, ["r"], "a"), card("b", 1, ["s"], "b")]
        def choose(wait, budget=999):
            return select(wait, rows, trusted_refs={"r", "s"}, slots=1, bytes_budget=budget)
        first = choose({})
        self.assertEqual({"b": 1}, first["waiting"])
        self.assertEqual("selected", choose(first["waiting"])["decisions"]["b"])
        self.assertFalse(choose({}, budget=1)["broadcasts"])

    def test_different_question_does_not_create_a_second_vote(self):
        items = [card("a",3,["r"],"first question"),
                 card("b",2,["r"],"reworded question"),
                 card("c",1,["s"],"independent question")]
        selected = select({},items,trusted_refs={"r","s"},slots=2,bytes_budget=1024)
        self.assertEqual(selected["decisions"],{"a":"selected","b":"same_evidence","c":"selected"})
