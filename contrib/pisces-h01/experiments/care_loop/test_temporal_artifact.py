import unittest
from .temporal_artifact_eval import experiment
class TemporalArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.rows,cls.summary=experiment()
    def select(self,mode,condition,tick):return [r for r in self.rows if r["mode"]==mode and r["condition"]==condition and r["tick"]==tick]
    def test_paired_sources_and_cleanup(self):
        by={}
        for r in self.rows:
            key=(r["seed"],r["initial"],r["condition"],r["tick"])
            self.assertEqual(by.setdefault(key,r["source_digest"]),r["source_digest"])
            self.assertTrue(r["cleaned"])
        self.assertEqual(len(by),240)
    def test_actual_goal_revision_and_stable(self):
        self.assertEqual(sum(r["improvement"] for r in self.select("revised","explicit_revision",1)),10)
        self.assertEqual(sum(r["improvement"] for r in self.select("frozen","explicit_revision",1)),0)
        self.assertEqual(sum(r["improvement"] for r in self.select("revised","stable",1)),10)
    def test_hidden_change_not_magic(self):
        self.assertEqual(sum(r["wrong"] for r in self.select("revised","hidden_change",1)),10)
    def test_handled_no_write_and_refusal_controls(self):
        for condition in ("handled","revoked","read_denied","write_denied","unknown"):
            self.assertEqual(sum(r["writes"] for r in self.select("revised",condition,1)),0)
    def test_repeat_no_effect(self):
        self.assertEqual(sum(r["reads"]+r["writes"] for r in self.rows if r["tick"]==2),0)
