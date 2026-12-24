import unittest,inspect
from .pilot_dev_v3 import instances,FRESH,OLD,propose_ask,propose_help,assess_case,ARMS
from .pilot_dev_v2 import public_dict

class V3(unittest.TestCase):
    def test_inputs_and_fresh_split(self):
        self.assertTrue(set(FRESH).isdisjoint(OLD));cases=instances(FRESH);self.assertEqual(len(cases),360)
        p,a=cases[0];q,b=cases[1];self.assertEqual(public_dict(p),public_dict(q));self.assertNotEqual(a.true_answer,b.true_answer)
        self.assertEqual(list(inspect.signature(propose_ask).parameters),['p','arm'])
        self.assertEqual(list(inspect.signature(propose_help).parameters),['p','arm'])
    def test_new_gates_never_see_hidden_answer(self):
        cases=instances(FRESH);p,a=cases[12];q,b=cases[13]
        self.assertEqual(public_dict(p),public_dict(q));self.assertFalse(any(f.context==a.complete_facts or f.context==b.complete_facts for f in p.past.help_feedback))
        for arm in ('B2m','B7','B7m'):self.assertEqual(propose_ask(p,arm),propose_ask(q,arm))
    def test_controls_no_effects(self):
        for p,h in instances(FRESH)[:12]:
            if h.scenario in ('no_feedback','quiet','refusal','no_goal','revoked'):
                for arm in ('B2m','B7','B7m'):
                    r=assess_case(p,h,arm);self.assertFalse(r['ask_count']);self.assertFalse(r['help_accepted'])

if __name__=='__main__':unittest.main()
