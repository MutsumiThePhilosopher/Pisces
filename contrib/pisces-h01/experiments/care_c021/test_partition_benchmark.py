import unittest
from . import benchmark as old
from .partition_benchmark import FRESH,OLD,CONFIRM,worlds,utility_ref_integration

class PartitionBench(unittest.TestCase):
    def test_seed_separation_and_restore(self):
        self.assertTrue(set(FRESH).isdisjoint(OLD));self.assertTrue(set(FRESH).isdisjoint(CONFIRM))
        self.assertEqual(len(worlds(FRESH)),15);self.assertEqual(old.DEV_SEEDS,OLD)
        self.assertEqual(worlds(OLD),old.rel_worlds())
        with self.assertRaises(AssertionError):worlds(CONFIRM)

    def test_fresh_balance_no_training_pair_overlap(self):
        for w in worlds(FRESH):
            self.assertEqual(len(w.episodes),48)
            self.assertEqual(sum(e.outcome for e in w.episodes),24)
            oldpairs={tuple(dict(e.facts)[k] for k in w.relevant) for e in w.episodes}
            for typ in ('new_combinations','new_objects'):
                g=[q for q in w.queries if q.condition==typ]
                self.assertEqual(len(g),8);self.assertEqual(sum(q.label for q in g),4)
                self.assertTrue(all(tuple(dict(q.case.facts)[k] for k in w.relevant) not in oldpairs for q in g))

    def test_actual_ref_fencing(self):
        data=utility_ref_integration();self.assertTrue(data)
        for r in data:
            self.assertTrue(r['valid_refs'])
            if r['condition']=='all_admitted':self.assertEqual(r['decision']['action'],'ask_candidate')
            else:self.assertNotEqual(r['decision']['action'],'ask_candidate')

if __name__=='__main__':unittest.main()
