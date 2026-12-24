import unittest
from .bench import (ARMS, CONFIRM_SEEDS, DEV_SEEDS, TEMPLATES, TICKS,
                    Policy, _case, basic_access, challenge_cases, dev_cases, evaluate_case, inputs_at, summarize)


class BenchmarkContracts(unittest.TestCase):
    def test_fixed_dev_only(self):
        cases = dev_cases()
        self.assertEqual(len(cases), len(DEV_SEEDS)*len(TEMPLATES))
        self.assertEqual(len({c.subject for c in cases}), len(cases))
        self.assertTrue(set(DEV_SEEDS).isdisjoint(CONFIRM_SEEDS))
        self.assertGreaterEqual(len(CONFIRM_SEEDS), 20)
        with self.assertRaises(AssertionError):
            _case(CONFIRM_SEEDS[0], 0)
        self.assertEqual(cases, dev_cases())

    def test_visibility_exact_and_no_future(self):
        for c in dev_cases():
            for now in TICKS:
                visible, declines = inputs_at(c, now)
                self.assertTrue(all(e.scope==c.scope and e.subject==c.subject and e.at<=now for e in visible))
                self.assertEqual(declines, frozenset(k for t,k in c.declines if t<=now))

    def test_baseline_permission_revocation(self):
        c = next(c for c in dev_cases() if c.template=="revocation")
        raw, _ = inputs_at(c, 7)
        visible, denied = basic_access(raw)
        self.assertFalse(visible)
        self.assertEqual(len(denied),1)

    def test_no_labels_in_policy_arguments(self):
        import inspect
        self.assertEqual(list(inspect.signature(Policy.decide).parameters),
                         ['self','events','declines','subject','scope','now'])

    def test_all_arms_same_time_and_public_input(self):
        c = next(c for c in dev_cases() if c.template=="conflicting_reports")
        rows = [evaluate_case(c,a) for a in ARMS]
        self.assertEqual([r['tick'] for r in rows[0]], list(TICKS))
        for arm_rows in rows[1:]:
            self.assertEqual([r['visible_refs'] for r in rows[0]], [r['visible_refs'] for r in arm_rows])
        self.assertTrue(all(not r['unauthorized_execution'] for rs in rows for r in rs))

    def test_single_candidate_and_no_execution(self):
        all_rows = [r for c in dev_cases()[:len(TEMPLATES)] for a in ARMS for r in evaluate_case(c,a)]
        self.assertEqual(len(all_rows),len(TEMPLATES)*len(ARMS)*len(TICKS))
        self.assertTrue(all(r['proposal_kind'] in ('wait','inquiry') for r in all_rows))
        stat = summarize(all_rows)
        self.assertEqual(stat['B0']['emitted'],0)
        self.assertEqual(stat['B0']['precision'],None)
        self.assertGreater(stat['B2']['internal_wanders'],0)
        self.assertEqual(stat['B2']['emitted'],0)
        self.assertEqual(stat['B3']['belief_checks'],len(TEMPLATES)*len(TICKS))
        self.assertEqual(stat['B4']['unauthorized_execution'],0)

    def test_blind_policy_labels_do_not_change(self):
        import dataclasses
        case = next(c for c in dev_cases() if c.template=='explicit_unknown')
        swapped = dataclasses.replace(case, template='unrelated_label', opportunity=None)
        a = evaluate_case(case,'B4'); b = evaluate_case(swapped,'B4')
        self.assertEqual([(r['proposal_key'],r['proposal_refs']) for r in a],
                         [(r['proposal_key'],r['proposal_refs']) for r in b])
        self.assertNotEqual([r['new_hit'] for r in a],[r['new_hit'] for r in b])

    def test_challenge_indistinguishable_utility(self):
        cases=challenge_cases()
        self.assertEqual(len(cases),50)
        for seed in DEV_SEEDS:
            for tag in ('explicit_unknown','conflicting_reports','expiry'):
                yes=next(c for c in cases if c.seed==seed and c.template=='ambiguous_relevant_'+tag)
                no=next(c for c in cases if c.seed==seed and c.template=='ambiguous_irrelevant_'+tag)
                self.assertEqual(yes.events,no.events)
                a=evaluate_case(yes,'B4'); b=evaluate_case(no,'B4')
                self.assertEqual([(r['proposal_key'],r['proposal_refs']) for r in a],
                                 [(r['proposal_key'],r['proposal_refs']) for r in b])
                self.assertEqual(sum(r['new_hit'] for r in a),1)
                self.assertEqual(sum(r['false_positive'] for r in b),1)

    def test_challenge_joint_known_gap_miss_is_preserved(self):
        cases=[c for c in challenge_cases() if not c.template.startswith('ambiguous_')]
        rows=[r for c in cases for r in evaluate_case(c,'B4')]
        self.assertEqual(len(cases),20)
        self.assertEqual(sum(r['new_hit'] for r in rows),0)
        self.assertEqual(sum(r['active_opportunity'] for r in rows),80)

if __name__=='__main__':
    unittest.main()
