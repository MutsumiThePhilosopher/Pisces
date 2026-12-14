import random
import unittest
from .encounters import ACTIONS,IDENTITIES,PARTIES,ROLES,WORDS,all_questions,cases,pool,sample


class Encounters(unittest.TestCase):
    def test_observations_contain_no_oracle_fields(self):
        for scene,_,question in cases("fit",47,100):
            seen = scene.observed()
            self.assertIn(len(seen),(7,8))
            for text,dt in seen:
                self.assertIs(type(text),str)
                self.assertIs(type(dt),int)
                self.assertGreater(dt,0)
            self.assertNotIn(question.text,[x[0] for x in seen])

    def test_intervene_on_exactly_one_event_in_a_pair(self):
        for split in IDENTITIES:
            for left,right,question in cases(split,731,48):
                i,e = left.evidence(question)
                j,f = right.evidence(question)
                self.assertEqual((i,e.dt,e.role,e.group),(j,f.dt,f.role,f.group))
                self.assertNotEqual(e.day,f.day)
                self.assertEqual([k for k,(x,y) in enumerate(zip(left.observed(),right.observed(),strict=True))
                                  if x!=y],[i])
                for ask in all_questions(split,left,0):
                    if (ask.group,ask.role)!=(question.group,question.role):
                        self.assertEqual(left.evidence(ask),right.evidence(ask))

    def test_disjoint_phrasings_names_and_full_pool(self):
        texts,entities = set(),set()
        for split in IDENTITIES:
            announcements,queries = pool(split)
            names = set(IDENTITIES[split]+PARTIES[split])
            self.assertFalse(entities&names)
            self.assertFalse(texts&set(announcements+queries))
            texts.update(announcements+queries)
            entities.update(names)
            for scene,twin,q in cases(split,173,50):
                self.assertIn(q.text,queries)
                for history in (scene,twin):
                    self.assertTrue({text for text,dt in history.observed()}<=set(announcements))

    def test_chronology_resolved_by_source(self):
        rng = random.Random(876)
        outcomes = set()
        for _ in range(64):
            scene = sample("fit",rng)
            queries = all_questions("fit",scene,0)
            self.assertEqual(len(queries),2*len(ROLES))
            indexes = set()
            for q in queries:
                i,e = scene.evidence(q)
                indexes.add(i)
                outcomes.add(e.day)
                self.assertEqual((e.role,e.group),(q.role,q.group))
                receipts = [scene.execute(q,a) for a in ACTIONS]
                self.assertFalse(receipts[-1]["opened"])
                self.assertNotIn("correct",receipts[-1])
                self.assertEqual([scene.score(q,r) for r in receipts],[int(k==e.day) for k in range(8)])
            self.assertEqual(len(indexes),6)
            with self.assertRaises(ValueError):
                scene.execute(queries[0],"real")
        self.assertEqual(outcomes,set(range(len(WORDS))))
