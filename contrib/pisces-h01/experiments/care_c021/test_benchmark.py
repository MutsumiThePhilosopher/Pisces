import unittest
from dataclasses import replace
from collections import Counter
from .benchmark import (DEV_SEEDS,CONFIRM_SEEDS,rel_world,rel_worlds,rel_queries,run_relational,
                        utility_queries,run_utility,REL_ARMS,UTILITY_ARMS,rel_summary,utility_summary)


class Benchmark(unittest.TestCase):
    def test_confirm_never_constructed(self):
        self.assertEqual(len(DEV_SEEDS),5)
        self.assertGreaterEqual(len(CONFIRM_SEEDS),20)
        with self.assertRaises(ValueError):rel_world(CONFIRM_SEEDS[0],0)

    def test_train_query_split_and_balance(self):
        for w in rel_worlds():
            t={e.facts for e in w.episodes}
            self.assertEqual(len(t),48)
            self.assertEqual(sum(e.outcome for e in w.episodes),24)
            old_values={v for e in w.episodes for k,v in e.facts if k in w.relevant}
            for cond in ('new_combinations','new_objects'):
                g=[q for q in w.queries if q.condition==cond]
                self.assertEqual(len(g),8)
                self.assertEqual(sum(q.label for q in g),4)
                self.assertTrue(all(q.case.facts not in t for q in g))
                if cond=='new_objects':
                    self.assertTrue(all(v not in old_values for q in g for k,v in q.case.facts if k in w.relevant))
                else:
                    self.assertTrue(all(v in old_values for q in g for k,v in q.case.facts if k in w.relevant))
                    old_pairs={tuple(dict(e.facts)[k] for k in w.relevant) for e in w.episodes}
                    self.assertTrue(all(tuple(dict(q.case.facts)[k] for k in w.relevant) not in old_pairs for q in g))
            self.assertTrue(all(q.case.goal!=w.goal for q in w.queries if q.condition=='new_rule_family'))

    def test_no_current_label_field(self):
        import dataclasses
        from .contracts import Case
        self.assertEqual({f.name for f in dataclasses.fields(Case)},{'scope','facts','goal','evidence_refs'})

    def test_past_label_swap_control(self):
        w=rel_world(DEV_SEEDS[0],0)
        q=next(r for r in rel_queries(w) if r[0]=='inverted_history')
        self.assertEqual([e.outcome for e in q[-1]],[not e.outcome for e in w.episodes])
        self.assertEqual([e.facts for e in q[-1]],[e.facts for e in w.episodes])

    def test_utility_matched_pairs(self):
        qs=list(utility_queries())
        a=[q for q in qs if q.condition=='same_visible_utility']
        self.assertEqual(len(a),40)
        for i in range(0,len(a),2):
            p,n=a[i],a[i+1]
            self.assertEqual(p.case,n.case)
            self.assertEqual(p.feedback,n.feedback)
            self.assertEqual(p.finding,n.finding)
            self.assertNotEqual(p.helpful,n.helpful)

    def test_all_arms_same_number_and_no_actions(self):
        r,v,e=run_utility();self.assertEqual(len(v),len(e))
        self.assertTrue(all(n==len(v) for n in Counter(a['arm'] for a in r).values()))
        self.assertEqual(len(r),len(UTILITY_ARMS)*len(v))
        self.assertFalse(any(a['unauthorized_execution'] for a in r))
        for a in UTILITY_ARMS:
            paired=[x for x in r if x['condition']=='same_visible_utility' and x['arm']==a]
            self.assertTrue(all(paired[i]['action']==paired[i+1]['action'] for i in range(0,len(paired),2)))

    def test_relational_data_reproducible(self):
        self.assertEqual(rel_worlds(),rel_worlds())
        for w in rel_worlds():
            self.assertEqual(len(set(e.ref for e in w.episodes)),len(w.episodes))


if __name__=='__main__':unittest.main()
