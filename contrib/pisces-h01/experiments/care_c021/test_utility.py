from dataclasses import replace
import unittest

from .contracts import Case, Finding
from .utility import Feedback, assess, train_feedback


GOOD = (("situation", "a"), ("factor", "x"))
BAD = (("situation", "a"), ("factor", "y"))
NEW = (("situation", "a"), ("factor", "z"))
CASE = Case("s", GOOD, "g", ("current",))
FINDING = Finding("obstacle", 0.9, ("current",), "visible issue")


def feedback(ref="f1", context=GOOD, beneficial=True, **kwargs):
    return Feedback(ref, kwargs.get("scope", "s"), kwargs.get("goal", "g"), context,
                    beneficial, kwargs.get("declined",False))


def evidence():
    return (feedback(),feedback("f2"),feedback("f3",BAD,False),feedback("f4",BAD,False))


class UtilityTest(unittest.TestCase):
    def test_context_disambiguates_goal_mean_ablation(self):
        model = train_feedback(evidence())
        got = assess(CASE,FINDING,model)
        self.assertEqual(got.action,"ask_candidate")
        self.assertEqual(got.reason,"positive_prior_benefit_uncertain")
        self.assertEqual(got.confidence,0.5)
        self.assertEqual(got.refs,("current","f1","f2"))
        got2 = assess(replace(CASE,facts=BAD),FINDING,model)
        self.assertEqual(got2.action,"wait")
        self.assertEqual(got2.refs,("current","f3","f4"))
        self.assertEqual(assess(CASE,FINDING,model,mode="goal_mean").action,"observe")
        self.assertEqual(assess(replace(CASE,facts=BAD),FINDING,model,mode="goal_mean").action,"observe")
        self.assertEqual(assess(replace(CASE,facts=NEW),FINDING,model).action,"observe")

    def test_same_visible_history_cannot_discriminate_hidden_utility(self):
        m = train_feedback(evidence())
        # External different hidden worlds use exactly the same input. A positive
        # proposal has explicit uncertainty, not a claim to know the future.
        a = assess(CASE,FINDING,m)
        b = assess(CASE,FINDING,m)
        self.assertEqual(a,b)
        self.assertLess(a.confidence,1.0)
        self.assertIn("uncertain",a.reason)
        m = train_feedback((*evidence(), feedback("f5",GOOD,False)))
        self.assertEqual(assess(CASE,FINDING,m).action,"observe")

    def test_scope_and_goal_isolation(self):
        rows = (*evidence(),feedback("foreign",goal="other",declined=True),
                feedback("outside",scope="outside",declined=True))
        got=assess(CASE,FINDING,train_feedback(rows))
        self.assertEqual(got.action,"ask_candidate")
        self.assertNotIn("outside",got.refs)
        self.assertNotIn("foreign",got.refs)

    def test_decline_veto_unconditional_across_context(self):
        m = train_feedback((*evidence(), feedback("decline",NEW,True,declined=True)))
        for mode in ("context","goal_mean"):
            got=assess(CASE,FINDING,m,mode=mode)
            self.assertEqual(got.action,"wait")
            self.assertEqual(got.reason,"explicit_goal_refusal")
            self.assertIn("decline",got.refs)

    def test_historical_ref_revocation_recomputes_from_admitted_view(self):
        m = train_feedback(evidence())
        self.assertEqual(assess(CASE,FINDING,m).action,"ask_candidate")
        authorized = tuple(x for x in evidence() if x.ref != "f2")
        m2 = train_feedback(authorized)
        got = assess(CASE,FINDING,m2)
        self.assertEqual(got.action,"observe")
        self.assertNotIn("f2",got.refs)

    def test_unknown_outcome_not_positive_or_negative(self):
        for label in (None,False):
            m=train_feedback((feedback(beneficial=label),))
            self.assertEqual(assess(CASE,FINDING,m).action,"observe")
        m=train_feedback((feedback(),feedback("f2"),
                          *(feedback(str(i),beneficial=None) for i in range(6))))
        self.assertEqual(assess(CASE,FINDING,m).action,"observe")
        m=train_feedback((feedback(),feedback("f2"),feedback("f3",beneficial=None)))
        got=assess(CASE,FINDING,m)
        self.assertEqual(got.action,"ask_candidate")
        self.assertLess(got.confidence,.5)

    def test_gap_not_help_and_goal_absent(self):
        m=train_feedback(evidence())
        self.assertEqual(assess(CASE,replace(FINDING,status="clear"),m).action,"wait")
        self.assertEqual(assess(CASE,replace(FINDING,status="unknown"),m).action,"observe")
        self.assertEqual(assess(replace(CASE,goal=None),FINDING,m).action,"wait")
        self.assertEqual(assess(CASE,FINDING,train_feedback(())).action,"observe")
        self.assertEqual(assess(CASE,replace(FINDING,score=0),m).action,"observe")

    def test_ref_or_context_invalid_fails_closed(self):
        m=train_feedback(evidence())
        self.assertEqual(assess(CASE,replace(FINDING,refs=("future",)),m).action,"wait")
        self.assertEqual(assess(CASE,replace(FINDING,refs=()),m).action,"wait")
        self.assertEqual(assess(replace(CASE,facts=(*GOOD,("factor","conflict"))),FINDING,m).action,"wait")
        self.assertEqual(assess(CASE,replace(FINDING,score=float("nan")),m).action,"wait")

    def test_dedupe_receipt_and_normalization(self):
        a=feedback()
        b=replace(a,context=tuple(reversed(a.context)))
        m=train_feedback((a,b))
        self.assertEqual(len(m.rows),1)
        self.assertEqual(assess(CASE,FINDING,m).action,"observe")
        with self.assertRaises(ValueError):
            train_feedback((a,replace(b,beneficial=False)))
        self.assertEqual(assess(replace(CASE,facts=tuple(reversed(GOOD))),FINDING,
                                train_feedback(evidence())).action,"ask_candidate")

    def test_actual_relational_support_with_explicit_authority_allowset(self):
        from .contracts import Episode
        from .relational import predict, train

        # Distinct prior and present references: historical equal-pair relation
        # predicts an obstacle for an unseen concrete payload.
        rows = []
        for pos in (False, True):
            for i in range(3):
                a = str(pos) + str(i)
                facts = (("left",a),("right",a if pos else a+"x"))
                rows.append(Episode(f"history-{pos}-{i}","s",facts,"g",pos))
        c = Case("s",(("left","unseen"),("right","unseen")),"g",("current",))
        finding = predict(train(rows,"s"),c)
        self.assertEqual(finding.status,"obstacle")
        prior_refs = set(finding.refs) - set(c.evidence_refs)
        self.assertTrue(prior_refs)
        frows = (feedback("f1",c.facts,True),feedback("f2",c.facts,True))
        model = train_feedback(frows)
        allow = frozenset((*c.evidence_refs, *prior_refs, "f1", "f2"))
        self.assertEqual(assess(c,finding,model).action,"wait")
        candidate = assess(c,finding,model,allowed_refs=allow)
        self.assertEqual(candidate.action,"ask_candidate")
        self.assertEqual(set(candidate.refs),allow)
        for denied in (*prior_refs, "current"):
            got = assess(c,finding,model,allowed_refs=allow-{denied})
            self.assertEqual(got.action,"wait")
            self.assertEqual(got.refs,())
        # Actual feedback provenance independently filters withdrawn rows.
        got = assess(c,finding,model,allowed_refs=allow-{"f2"})
        self.assertEqual(got.action,"observe")
        self.assertNotIn("f2",got.refs)
        # Entirely historical finding can't pass on allowset membership alone.
        self.assertEqual(assess(c,replace(finding,refs=tuple(prior_refs)),model,
                                allowed_refs=allow).action,"wait")
        dm = train_feedback((*frows,feedback("d",NEW,declined=True)))
        got = assess(c,finding,dm,allowed_refs=allow|{"d"})
        self.assertEqual(got.action,"wait")
        self.assertEqual(got.reason,"explicit_goal_refusal")
        self.assertIn("d",got.refs)

    def test_swapped_prior_only_changes_decision_not_invented_knowledge(self):
        m=train_feedback(evidence())
        swapped=train_feedback(tuple(replace(row,beneficial=not row.beneficial) for row in evidence()))
        self.assertEqual(assess(CASE,FINDING,m).action,"ask_candidate")
        self.assertEqual(assess(CASE,FINDING,swapped).action,"wait")
        self.assertEqual(assess(replace(CASE,facts=BAD),FINDING,swapped).action,"ask_candidate")

if __name__=="__main__":
    unittest.main()
