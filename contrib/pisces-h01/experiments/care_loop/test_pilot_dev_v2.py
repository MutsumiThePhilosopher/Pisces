import inspect,unittest
from collections import Counter
from .pilot_dev_v2 import instances,public_dict,propose_ask,propose_help,ARMS,assess_case

class PilotV2(unittest.TestCase):
    def test_public_pair_identical_and_balanced_prior(self):
        cases=list(instances());pairs=0
        for (p,a),(q,b)in zip(cases,cases[1:]):
            if a.scenario=='ask_obstacle'and b.scenario=='ask_clear':
                pairs+=1;self.assertEqual(public_dict(p),public_dict(q));self.assertNotEqual(a.true_answer,b.true_answer)
                self.assertEqual(Counter(f.beneficial for f in p.past.inquiry_feedback),{True:192,False:192})
                self.assertEqual(Counter(f.beneficial for f in p.past.help_feedback),{True:48,False:48})
                self.assertFalse(any(f.context==a.complete_facts for f in p.past.help_feedback))
                self.assertFalse(any(f.context==b.complete_facts for f in p.past.help_feedback))
        self.assertEqual(pairs,30)
    def test_candidate_functions_public_only(self):
        self.assertEqual(list(inspect.signature(propose_ask).parameters),['p','arm'])
        self.assertEqual(list(inspect.signature(propose_help).parameters),['p','arm'])
    def test_hidden_flip_never_changes_ask_candidate(self):
        p,a,q,b = (lambda x:(x[0][0],x[0][1],x[1][0],x[1][1]))(list(instances()))
        for arm in ARMS:self.assertEqual(propose_ask(p,arm),propose_ask(q,arm))
    def test_authority_prevents_forbidden_effect(self):
        cases=list(instances())[:12]
        for p,h in cases:
            if h.scenario in ('no_goal','quiet','refusal','revoked'):
                for arm in ARMS:
                    row=assess_case(p,h,arm);self.assertFalse(row['ask_count']);self.assertFalse(row['help_accepted'])

if __name__=='__main__':unittest.main()
