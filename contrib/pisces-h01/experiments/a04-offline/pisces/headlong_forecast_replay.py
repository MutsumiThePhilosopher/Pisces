"""Paired receipt-calibration experiment with held-out synthetic effects."""

import csv

from .evidence import _json
from .headlong_cognition_replay import Frames, meeting_fixture, _tool
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .scenario import MONDAY, WEDNESDAY


def _observation(bench, frames, outcome, delta):
    updated = [
        frames.set("work:verify", _tool("calendar_checked", delta, calendar_result=outcome)),
        frames.set("work:backup", _tool("backup_draft_prepared", 1)),
    ]
    _result(bench.inject("events", events=updated))


def _apply(bench, proposal):
    return _result(bench.inject("execute_plan", plan_id=proposal["plan_id"], action="verify"))


def _cohort(directory, outcome, delta):
    bench = HeadlongReplay(directory)
    frames = Frames()
    try:
        bench.start()
        _result(bench.inject("events", at=MONDAY, events=meeting_fixture(frames)))
        overrides = {"prediction": "receipt_calibrated"}
        initial = _result(bench.inject("plan", at=WEDNESDAY + 1, mechanisms=overrides))
        first = initial["actions"]["verify"]["shadow"]
        for _ in range(2):
            _observation(bench, frames, outcome, delta)
            executed = _apply(bench, _result(bench.inject("plan")))
            duplicate = _result(bench.inject("execute_plan", plan_id=executed["plan_id"], action="verify"))
            if duplicate != executed:
                raise RuntimeError("an outcome receipt changed on retry")
        _observation(bench, frames, outcome, delta)
        common = frames.set("fixture-clock", "same probe input", "observe")
        _result(bench.inject("event", event=common))
        control = _result(bench.inject("plan"))
        learned = _result(bench.inject("plan", mechanisms=overrides))
        fact = _apply(bench, learned)
        estimate = learned["actions"]["verify"]["shadow"]
        observed = fact["receipt"]["calendar_result"]
        probability = estimate["outcome_probabilities"][observed]
        held_out_effect = fact["receipt"]["action_id"]
        evidence = {
            "visible_state": learned["public"],
            "same_final_observation": common,
            "cold_forecast": first,
            "calibrated_forecast": estimate,
            "measured": {"outcome": observed, "load": fact["actual"]["load_after"], "effect_id": held_out_effect},
            "baseline": {"load_absolute_error": abs(control["actions"]["verify"]["load_after"] - fact["actual"]["load_after"]),
                         "brier": 0.25},
            "calibrated": {"load_absolute_error": abs(learned["actions"]["verify"]["load_after"] - fact["actual"]["load_after"]),
                           "brier": (1 - probability) ** 2},
        }
        _json(bench.output / "evidence.json", evidence)
        return evidence
    finally:
        bench.stop()


def run_forecast(output):
    output.mkdir(parents=True, exist_ok=False)
    pending = _cohort(output / "pending-history", "confirmation_pending", 4)
    confirmed = _cohort(output / "confirmed-history", "confirmed", 2)
    cases = [pending, confirmed]
    checks = {
        "cold_branch_discloses_no_experience": all(
            case["cold_forecast"]["support"] == 0 and case["cold_forecast"]["outcome_probabilities"] is None for case in cases
        ),
        "identical_current_view_and_final_public_event": (
            pending["visible_state"] == confirmed["visible_state"]
            and pending["same_final_observation"] == confirmed["same_final_observation"]
        ),
        "two_distinct_completed_effects_per_history": all(
            case["calibrated_forecast"]["support"] == 2 and len(set(case["calibrated_forecast"]["evidence"])) == 2
            for case in cases
        ),
        "held_out_own_effect_is_absent_from_forecast_inputs": all(
            case["measured"]["effect_id"] not in case["calibrated_forecast"]["evidence"] for case in cases
        ),
        "experience_changes_the_direction_of_external_predictions": (
            pending["calibrated_forecast"]["outcome_probabilities"]["confirmation_pending"]
            > confirmed["calibrated_forecast"]["outcome_probabilities"]["confirmation_pending"]
        ),
        "load_error_improves_against_fixed_rule": all(
            case["calibrated"]["load_absolute_error"] < case["baseline"]["load_absolute_error"] for case in cases
        ),
        "binary_outcome_brier_improves_against_equal_prior": all(
            case["calibrated"]["brier"] < case["baseline"]["brier"] for case in cases
        ),
    }
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("observed_outcome", "arm", "held_out_effects", "load_absolute_error", "brier"))
        for case in cases:
            for arm in ("baseline", "calibrated"):
                writer.writerow((case["measured"]["outcome"], arm, 1, case[arm]["load_absolute_error"], case[arm]["brier"]))
    report = {"passed": all(checks.values()), "checks": checks, "held_out_effects": 2,
              "experience_effects_per_history": 2, "scope": "step_3_synthetic_forecast_calibration",
              "headlong_commit": PIN, "source": SOURCE}
    _json(output / "summary.json", report)
    return report
