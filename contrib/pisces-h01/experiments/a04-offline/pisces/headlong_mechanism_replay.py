"""Paired native Headlong replays for one-at-a-time mechanism substitution."""

import csv

from .evidence import _json
from .headlong_cognition_replay import Frames, meeting_fixture
from .headlong_contract import VERSION
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .scenario import MONDAY, WEDNESDAY
from .storage import digest, encode


ARMS = {
    "rule": {},
    "prediction": {"prediction": "reserve_load"},
    "attention": {"attention": "load_first"},
    "experience": {"experience": "without_memo"},
}


def _arm(directory, overrides, inputs):
    replay = HeadlongReplay(directory)
    try:
        replay.start()
        before = _result(replay.inject("snapshot"))
        unsupported = replay.inject("event", contract_version=VERSION + 1, at=WEDNESDAY + 100,
                                    event={**inputs[0], "event_id": "unknown-version"})
        after = _result(replay.inject("snapshot"))
        _result(replay.inject("events", at=MONDAY, events=inputs))
        plan = _result(replay.inject("plan", at=WEDNESDAY + 1, mechanisms=overrides))
        action = _result(replay.inject("execute_plan", plan_id=plan["plan_id"], action=plan["baseline"]))
        repeated = _result(replay.inject("execute_plan", plan_id=plan["plan_id"], action=plan["baseline"]))
        evidence = {"plan": plan, "receipt": action, "effects": replay.effect_counts(),
                    "identical_receipt_on_replay": repeated == action,
                    "unsupported_version_rejected_before_write": (
                        unsupported["status"] == "rejected" and before["cursor"] == after["cursor"] == 0
                    ),
                    "trajectory": str(replay.trace.relative_to(replay.output))}
        _json(replay.output / "case.json", evidence)
        return evidence
    finally:
        replay.stop()


def run_mechanisms(output):
    output.mkdir(parents=True, exist_ok=False)
    inputs = meeting_fixture(Frames())
    evidence = {name: _arm(output / name, overrides, inputs) for name, overrides in ARMS.items()}
    rule, prediction, attention, experience = (evidence[name] for name in ARMS)
    original = rule["plan"]
    checks = {
        "all_arms_use_the_same_input_revisions_and_cursor": all(
            arm["plan"]["decision_state"] == original["decision_state"] for arm in evidence.values()
        ),
        "unknown_contract_is_rejected_before_any_write": all(
            arm["unsupported_version_rejected_before_write"] for arm in evidence.values()
        ),
        "all_arms_return_a_single_stable_receipt_per_plan": all(
            arm["identical_receipt_on_replay"] and arm["receipt"]["contract_version"] == VERSION
            for arm in evidence.values()
        ),
        "rule_route_retains_verify_and_backup": original["baseline"] == "verify"
        and rule["receipt"]["receipt"]["backup"]["observation"] == "backup_draft_prepared"
        and rule["receipt"]["match"],
        "prediction_swap_changes_forecast_not_actual_work": (
            prediction["receipt"]["actual"] == rule["receipt"]["actual"]
            and prediction["receipt"]["prediction"]["load_after"] == rule["receipt"]["prediction"]["load_after"] + 1
            and not prediction["receipt"]["match"]
        ),
        "attention_swap_changes_choice_without_new_authority": (
            set(attention["plan"]["actions"]) == set(original["actions"]) and attention["plan"]["baseline"] == "rest"
            and attention["effects"] == {"effects": [], "receipts": 0}
        ),
        "experience_swap_withholds_memo_and_review": (
            experience["plan"]["public"]["memo"] is None and "review" not in experience["plan"]["actions"]
            and experience["receipt"]["actual"] == rule["receipt"]["actual"]
        ),
        "only_the_selected_mechanism_changes": all(
            arm["plan"]["mechanisms"] == {**original["mechanisms"], **ARMS[name]} for name, arm in evidence.items()
        ),
    }
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "decisions", "selected", "predicted_load", "actual_load", "effects"))
        for name, arm in evidence.items():
            receipt = arm["receipt"]
            writer.writerow((name, 1, receipt["action"], receipt["prediction"]["load_after"],
                             receipt["actual"]["load_after"], len(arm["effects"]["effects"])))
    summary = {"passed": all(checks.values()), "checks": checks, "contract_version": VERSION,
               "same_input_digest": digest(encode(inputs)), "headlong_commit": PIN, "source": SOURCE,
               "scope": "step_2_local_synthetic_mechanism_substitution", "arms": len(ARMS), "decisions_per_arm": 1}
    _json(output / "summary.json", summary)
    return summary
