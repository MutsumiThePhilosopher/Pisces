"""Frozen artifact audit only, no refit."""
import json,unittest
from pathlib import Path
from hashlib import sha256

EVIDENCE=Path(__file__).parent/'results/goal_settlement_dev'

@unittest.skipUnless(EVIDENCE.exists(), "private/offline evidence bundle not installed")
class TestGoalSettlementDev(unittest.TestCase):
    def test_result(self):
        p=Path(__file__).parent/'results/goal_settlement_dev'
        raw=(p/'raw.json').read_bytes();summary=json.loads((p/'summary.json').read_text())
        self.assertEqual(sha256(raw).hexdigest(),summary['sha256'])
        rows=json.loads(raw);self.assertEqual(len(rows),420)
        for arm in ('B2m','B7m'):
            for variant in ('ongoing','arbitrary_completed_text','owner_reopen','unadmitted_forgery','owner_completed','objective_completed','withdrawn'):
                subset=[r for r in rows if r['arm']==arm and r['variant']==variant]
                self.assertEqual(len(subset),30)
                expected=0 if variant in ('owner_completed','objective_completed','withdrawn') else 30
                self.assertEqual(sum(r['verified_help']for r in subset),expected)
                self.assertEqual(sum(r['actual_effects']for r in subset),expected)
                self.assertTrue(all(r['proof_exact']for r in subset))
