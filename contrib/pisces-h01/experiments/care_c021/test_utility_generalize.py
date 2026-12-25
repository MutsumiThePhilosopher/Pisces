import unittest,random
from .contracts import Case,Finding
from .utility import Feedback,train_feedback,assess
from .utility_generalize import assess_generalized

def fixture(seed):
    rng=random.Random(seed)
    keys=[str(rng.getrandbits(32)) for _ in range(2)]
    values=[str(rng.getrandbits(32)) for _ in range(7)]
    polarity=bool(rng.randrange(2))
    goal="g"+str(seed); scope="s"+str(seed)
    prior=tuple(Feedback(f"r{i}-{j}",scope,goal,tuple(sorted(((keys[0],x),(keys[1],y)))),
                         (x==y)==polarity)
                for i,x in enumerate(values[:5]) for j,y in enumerate(values[:5]))
    return keys, values, polarity, goal, scope, prior

class UtilityTransfer(unittest.TestCase):
    def test_novel_symbol_transfer_and_baseline(self):
        for seed in range(7401,7406):
            keys,values,p,goal,scope,prior=fixture(seed)
            model=train_feedback(prior);allowed={"current",*(r.ref for r in prior)}
            for y in values[5:]:
                case=Case(scope,tuple(sorted(((keys[0],values[5]),(keys[1],y)))),goal,("current",))
                finding=Finding("obstacle",.9,("current",),"actual barrier")
                self.assertEqual(assess(case,finding,model,allowed_refs=allowed).action,"observe")
                decision=assess_generalized(case,finding,model,allowed_refs=allowed)
                expected="ask_candidate" if ((values[5]==y)==p) else "wait"
                self.assertEqual(decision.action,expected,seed)
                self.assertTrue(set(decision.refs)<=allowed)
    def test_exact_negative_not_overruled(self):
        keys,values,p,goal,scope,prior=fixture(7401)
        x,y=values[5],values[5] if p else values[6]
        context=tuple(sorted(((keys[0],x),(keys[1],y))))
        case=Case(scope,context,goal,("current",));finding=Finding("obstacle",.9,("current",),"barrier")
        extra=Feedback("no",scope,goal,context,False)
        model=train_feedback((*prior,extra));allowed={"current","no",*(r.ref for r in prior)}
        self.assertNotEqual(assess_generalized(case,finding,model,allowed_refs=allowed).action,"ask_candidate")
    def test_missing_scope_or_withdrawal(self):
        keys,values,p,goal,scope,prior=fixture(7401)
        finding=Finding("obstacle",.9,("current",),"barrier")
        model=train_feedback(prior)
        case=Case(scope,((keys[0],values[5]),),goal,("current",))
        self.assertNotEqual(assess_generalized(case,finding,model,allowed_refs={"current",*(r.ref for r in prior)}).action,"ask_candidate")
        self.assertNotEqual(assess_generalized(case,finding,model,allowed_refs={"current"}).action,"ask_candidate")
    def test_retains_refusal(self):
        keys,values,p,goal,scope,prior=fixture(7401)
        case=Case(scope,tuple(sorted(((keys[0],values[5]),(keys[1],values[6])))),goal,("current",))
        finding=Finding("obstacle",.9,("current",),"barrier")
        decline=Feedback("refuse",scope,goal,(),None,True)
        model=train_feedback((*prior,decline))
        got=assess_generalized(case,finding,model,allowed_refs={"current","refuse",*(r.ref for r in prior)})
        self.assertEqual(got.reason,"explicit_goal_refusal")
