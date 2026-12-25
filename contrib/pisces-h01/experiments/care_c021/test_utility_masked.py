import unittest
from .contracts import Case,Finding
from .utility import Feedback,assess,train_feedback
from .utility_generalize import assess_generalized
from .utility_masked import assess_masked
from itertools import product

class Masked(unittest.TestCase):
    def setUp(self):
        # Training is balanced across two different observed absent schemas;
        # only actual past assistance of type missing field b was beneficial.
        rows=[]
        for i,j in product(range(5),repeat=2):
            rows.extend((Feedback(f"p{i}{j}","s","g",(("a",str(i)),("z",str(j))),True),
                         Feedback(f"n{i}{j}","s","g",(("a",str(i)),("b",str(j))),False)))
        self.rows=tuple(rows);self.model=train_feedback(self.rows)
        self.allowed={"current",*(r.ref for r in rows)}
        self.f=Finding("obstacle",.9,("current",),"necessary uncertainty")
    def test_new_object_missing_relevant_vs_irrelevant(self):
        c=Case("s",(("a","new"),("z","new2")),"g",("current",))
        self.assertEqual(assess(c,self.f,self.model,allowed_refs=self.allowed).action,"observe")
        self.assertEqual(assess_generalized(c,self.f,self.model,allowed_refs=self.allowed).action,"observe")
        self.assertEqual(assess_masked(c,self.f,self.model,allowed_refs=self.allowed).action,"ask_candidate")
        no=Case("s",(("a","new"),("b","new2")),"g",("current",))
        self.assertEqual(assess_masked(no,self.f,self.model,allowed_refs=self.allowed).action,"wait")
    def test_refusal_new_schema_and_withdrawal(self):
        c=Case("s",(("a","new"),("z","new2")),"g",("current",))
        decline=Feedback("r","s","g",(),None,True)
        got=assess_masked(c,self.f,train_feedback((*self.rows,decline)),allowed_refs=self.allowed|{"r"})
        self.assertEqual(got.reason,"explicit_goal_refusal")
        self.assertNotEqual(assess_masked(c,self.f,self.model,allowed_refs={"current"}).action,"ask_candidate")
        unseen=Case("s",(("a","new"),("q","new2")),"g",("current",))
        self.assertNotEqual(assess_masked(unseen,self.f,self.model,allowed_refs=self.allowed).action,"ask_candidate")
    def test_known_sparse_negative_not_overruled(self):
        c=Case("s",(("a","new"),("z","new2")),"g",("current",))
        x=Feedback("negative","s","g",c.facts,False)
        self.assertNotEqual(assess_masked(c,self.f,train_feedback((*self.rows,x)),
                           allowed_refs=self.allowed|{"negative"}).action,"ask_candidate")
