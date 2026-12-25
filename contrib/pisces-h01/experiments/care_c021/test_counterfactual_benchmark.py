import unittest
from .counterfactual_benchmark import OLD,FRESH,NEW,CONFIRM,worlds,run_worlds,utility_crosscheck

class CounterfactualBench(unittest.TestCase):
    def test_fresh_seed_split(self):
        self.assertTrue(set(NEW).isdisjoint(OLD+FRESH+CONFIRM))
        self.assertEqual(len(worlds(NEW)),15)
        with self.assertRaises(AssertionError):worlds(CONFIRM)

    def test_crosscheck_pairs_have_same_action(self):
        rows,*_=utility_crosscheck()
        keys={(r['seed'],r['world'],r['index'],r['arm']):r['action'] for r in rows if r['condition'] in ('new_combinations','new_objects')}
        inverted=[r for r in rows if r['condition']=='hidden_opposed_utility']
        self.assertEqual(len(inverted),480)
        self.assertTrue(all(r['action']==keys[(r['seed'],r['world'],r['index'],r['arm'])]for r in inverted))

if __name__=='__main__':unittest.main()
