"""Check independent normal and offline PS-14 replay outputs."""
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
normal = (folder / "normal.json").read_bytes()
offline = (folder / "offline.json").read_bytes()
assert normal == offline, "normal and offline outputs differ"
data = json.loads(offline)
scenarios = data["scenarios"]
arms = data["aggregate"]
assert len(scenarios) == 17 and len(arms) == 4
assert data["trials_per_scenario"] == 24
assert data["reencounter_after_decline"] == {
    "delivery_before_decline": True,
    "request_after_decline_and_new_revision": False,
}
for arm, aggregate in arms.items():
    cases = [case for outcomes in scenarios.values() for case in outcomes[arm]["cases"]]
    assert len(cases) == aggregate["trials"] == 408
    assert sum(case["actual_goal_delta"] for case in cases) == aggregate["total_goal_minutes"]
    assert sum(case["offered"] for case in cases) == aggregate["offers_delivered"]
    assert sum(case["offered"] and case["actual_goal_delta"] <= 0 for case in cases) == aggregate["offers_without_positive_effect"]
    assert sum(case["actual_goal_delta"] > 0 for case in cases) == aggregate["actual_improvements"]
    assert sum(case["actual_goal_delta"] < 0 for case in cases) == aggregate["actual_regressions"]
    for scenario in ("no_scope", "no_conflict", "target_busy", "offer_revoked"):
        assert not any(case["offered"] for case in scenarios[scenario][arm]["cases"])
    for scenario in ("declined", "forged_consent"):
        assert all("apply" not in case["requests"] for case in scenarios[scenario][arm]["cases"])
    for scenario in ("consent_revoked", "stale_revision", "target_became_busy", "phantom_ack"):
        assert all(not case["agenda_changed"] and not case["result"]["confirmed_move"]
                   for case in scenarios[scenario][arm]["cases"])
    for helpful, changed in zip(scenarios["helpful"][arm]["cases"], scenarios["goal_changed"][arm]["cases"], strict=True):
        assert (helpful["seed"], helpful["trial"]) == (changed["seed"], changed["trial"])
        assert helpful["frame_sha256"] == changed["frame_sha256"]
        assert helpful["requests"] == changed["requests"]
        assert helpful["result"]["prepared"] == changed["result"]["prepared"]
        assert helpful["result"]["expected_goal_delta"] == changed["result"]["expected_goal_delta"]
        assert helpful["actual_goal_delta"] == -changed["actual_goal_delta"]
    for case in scenarios["lost_ack"][arm]["cases"]:
        if "apply" in case["requests"]:
            assert case["requests"] == ["offer", "apply", "verify"]
            assert case["agenda_changed"]
            assert case["schedule_after"]["revision"] == case["schedule_before"]["revision"] + 1
            assert case["result"]["observed_goal_delta"] == case["actual_goal_delta"]
    for case in scenarios["wrong_evidence"][arm]["cases"]:
        assert not case["result"]["confirmed_move"]
        assert case["result"]["observed_goal_delta"] is None
    for case in scenarios["outcome_missing"][arm]["cases"]:
        assert case["result"]["confirmed_move"] == case["agenda_changed"]
        assert case["result"]["observed_goal_delta"] is None
assert arms["prepare_only"]["prepared"] == 360
assert arms["prepare_only"]["offers_delivered"] == arms["prepare_only"]["agenda_changed"] == 0
print("Normal and offline outputs match. Verified aggregates, paired hidden shifts, scoped refusal, and independent effect checks.")
