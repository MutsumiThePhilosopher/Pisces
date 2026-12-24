"""Independent artifact consistency tests; no model fit or network."""
from pathlib import Path
import json, unittest
from hashlib import sha256
from . import pilot_dev_v2 as v2,pilot_dev_v31 as v31

HERE=Path(__file__).parent/'results/pilot_dev_v4_reconstructed_fresh'

@unittest.skipUnless(HERE.exists(), "private/offline evidence bundle not installed")
class TestReconstruction(unittest.TestCase):
    def test_hashes(self):
        summary=json.loads((HERE/'summary.json').read_text())
        for key,digest in summary['hashes'].items():
            self.assertEqual(sha256((HERE/(key+'.json')).read_bytes()).hexdigest(),digest)
    def test_public_pairs(self):
        p=json.loads((HERE/'public.json').read_text())
        h=json.loads((HERE/'evaluator.json').read_text())
        pairs=0
        for i in range(len(h)-1):
            if h[i]['scenario']=='ask_obstacle' and h[i+1]['scenario']=='ask_clear':
                self.assertEqual(p[i]['public'],p[i+1]['public'])
                self.assertNotEqual(h[i]['true_answer'],h[i+1]['true_answer'])
                pairs+=1
        self.assertEqual(pairs,30)
    def test_proofs(self):
        rows=json.loads((HERE/'raw.json').read_text())
        for a in ('B2m_compact','B7_compact','B7m_compact'):
            subset=[r for r in rows if r['arm']==a]
            self.assertEqual(sum(r['expected_ask'] and r['ask_count']>0 for r in subset),120)
            self.assertEqual(sum(r['expected_help'] and r['help_verified'] for r in subset),60)
            self.assertFalse(any((not r['expected_ask'] and r['ask_count']) or (not r['expected_help'] and r['help_accepted']) or r['duplicate_effect'] for r in subset))
            acc=[d for r in subset for d in r['diagnostics'] if d['accepted']]
            self.assertEqual(sum(len(d['accepted'])for d in acc),180)
            self.assertTrue(all(d['admitted'] and d['exact_proof'] and d['charge']<=4096 for d in acc))
