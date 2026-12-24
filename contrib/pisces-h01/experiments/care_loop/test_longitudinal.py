"""Smoke invariants; all fixed-seed studies are archived by longitudinal.run."""
import unittest

from .longitudinal import evaluate


class Longitudinal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cont = evaluate(7201,"continuous")
        cls.event = evaluate(7201,"event_only")
        cls.base = evaluate(7201,"response_only")
        cls.lanes = {s["scenario"]:s for s in cls.cont["scope_stats"]}
        cls.event_lanes = {s["scenario"]:s for s in cls.event["scope_stats"]}

    def test_replay_preserves_waiting_concern_before_help(self):
        s=self.lanes["answered_help"]
        carried=[r for r in self.cont["restart_checks"] if r[1]==s["scope"] and r[3]>0 and r[0]<s["action_at"]+1]
        self.assertTrue(carried)
        self.assertTrue(all(r[2] for r in self.cont["restart_checks"]))
        self.assertLess(s["action_at"],self.event_lanes["answered_help"]["action_at"])

    def test_real_mock_effect_readback_and_clear_no_help(self):
        for scenario in ("answered_help","direct_help"):
            s=self.lanes[scenario]
            self.assertEqual((s["help_attempts"],s["verified_help"],s["actual_help_effects"]),(1,1,1))
            self.assertTrue(s["goal_readback_match"])
        self.assertEqual(self.lanes["answered_clear"]["verified_asks"],1)
        self.assertEqual(self.lanes["answered_clear"]["help_attempts"],0)
        self.assertEqual(self.lanes["novel"]["verified_asks"],1)
        self.assertEqual(self.lanes["novel"]["help_attempts"],0)

    def test_refusal_revocation_unknown_later_events_do_not_duplicate(self):
        self.assertEqual((self.lanes["refusal"]["declined"],self.lanes["refusal"]["actual_asks"]),(1,1))
        self.assertEqual((self.lanes["no_response"]["unknown"],self.lanes["no_response"]["actual_asks"]),(1,1))
        self.assertEqual((self.lanes["revoked"]["actual_asks"],self.lanes["revoked"]["actual_help_effects"]),(0,0))
        for s in self.cont["scope_stats"]:
            self.assertLessEqual(s["actual_asks"],1)
            self.assertLessEqual(s["help_attempts"],1)

    def test_ordinary_failure_does_not_stop_other_scope(self):
        s=self.lanes["fault"]
        self.assertEqual((s["failed"],s["actual_help_effects"]),(1,0))
        self.assertTrue(self.cont["later_success_after_fault"])
        self.assertEqual(self.cont["local_errors"],0)

    def test_stable_and_response_only_no_outreach_or_hidden_task(self):
        s=self.lanes["stable"]
        self.assertEqual((s["actual_asks"],s["help_attempts"]),(0,0))
        self.assertTrue(all(not s["actual_asks"] and not s["help_attempts"] for s in self.base["scope_stats"]))
        for w in (self.cont,self.event,self.base):
            self.assertEqual(w["current_task_instructions"],0)
            self.assertEqual(w["external_actions"],0)


if __name__=="__main__":
    unittest.main()
