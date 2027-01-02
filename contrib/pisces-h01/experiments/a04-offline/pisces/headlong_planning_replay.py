"""Headlong paired check-or-act pilot, with scoring outside the thinker."""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from math import isclose

from .evidence import _json
from .headlong_cognition_replay import Frames, _tool, meeting_fixture
from .headlong_planning import CHECK_COST, CONFIRMED, PENDING, WRONG_COST, compare
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .scenario import MONDAY, WEDNESDAY
from .storage import encode


HISTORIES = {
    "uncertain": (CONFIRMED, PENDING, CONFIRMED, PENDING),
    "confirmed": (CONFIRMED,) * 4,
    "pending": (PENDING,) * 4,
}
CASES = (
    ("balanced-pending-direct", "uncertain", PENDING, PENDING, "direct_only"),
    ("balanced-pending-check", "uncertain", PENDING, PENDING, "short_branch"),
    ("balanced-confirmed-direct", "uncertain", CONFIRMED, CONFIRMED, "direct_only"),
    ("balanced-confirmed-check", "uncertain", CONFIRMED, CONFIRMED, "short_branch"),
    ("known-confirmed", "confirmed", CONFIRMED, CONFIRMED, "short_branch"),
    ("known-pending", "pending", PENDING, PENDING, "short_branch"),
    ("misleading-sensor", "uncertain", PENDING, CONFIRMED, "short_branch"),
    ("resource-budget", "uncertain", PENDING, PENDING, "short_branch"),
    ("load-spike-after-check", "uncertain", PENDING, PENDING, "short_branch"),
)


def _calibration():
    # A fixed independent calibration split for the synthetic adapter.
    truth = (PENDING, CONFIRMED) * 10
    reports = tuple(CONFIRMED if i == 0 else PENDING if i == 9 else label for i, label in enumerate(truth))
    return {"correct": sum(a == b for a, b in zip(truth, reports)), "trials": len(truth)}


def _receipt_fixture(frames, report, actual_load=CHECK_COST):
    return [
        frames.set("work:verify", _tool("calendar_checked", actual_load, calendar_result=report)),
        frames.set("work:backup", _tool("backup_draft_prepared", 1)),
    ]


def _execute(replay, proposal, choice=None):
    return _result(replay.inject("execute_plan", plan_id=proposal["plan_id"], action=choice or proposal["baseline"]))


def _loss(truth, terminal, checked):
    correct = (terminal == "backup") == (truth == PENDING)
    return (0 if correct else WRONG_COST) + (CHECK_COST if checked else 0)


def _case(output, definition):
    name, history, truth, report, mode = definition
    replay = HeadlongReplay(output / name)
    frames = Frames()
    try:
        replay.start()
        _result(replay.inject("events", at=MONDAY, events=meeting_fixture(frames)))
        for i, old_result in enumerate(HISTORIES[history]):
            _result(replay.inject("events", at=WEDNESDAY + i + 1, events=_receipt_fixture(frames, old_result)))
            prior = _result(replay.inject("plan"))
            _execute(replay, prior, "verify")

        _result(replay.inject("events", events=[
            *_receipt_fixture(frames, report, 4 if name == "load-spike-after-check" else CHECK_COST),
            frames.set("calendar:calibration", encode(_calibration())),
            frames.set("load", "4" if name == "resource-budget" else "2"),
        ]))
        final_public = frames.set("fixture-clock", "same check-or-act probe", "observe")
        _result(replay.inject("event", event=final_public))
        plan = _result(replay.inject("plan", mechanisms={"prediction": "receipt_calibrated", "planning": mode}))
        count_before = replay.effect_counts()
        shadow = plan["planning"]
        first = _execute(replay, plan)
        count_after_first = replay.effect_counts()
        child = None
        if first["action"] == "verify":
            branch = _result(replay.inject("plan_followup", parent_plan_id=plan["plan_id"]))
            child = _execute(replay, branch)
            terminal = child["action"]
        else:
            terminal = first["action"]
        after = replay.effect_counts()
        fresh = after["effects"][len(count_before["effects"]):]
        one_step = len(count_after_first["effects"]) - len(count_before["effects"])
        record = {"case": name, "history": history, "mode": mode, "state": plan["public"],
                  "final_public": final_public, "legal": sorted(plan["actions"]),
                  "pre_effect_prediction": shadow, "first": first, "followup": child,
                  "actual_effects": fresh, "first_step_effects": one_step,
                  "scorer": {"truth": truth, "actual_report_if_checked": first["receipt"].get("calendar_result"),
                             "terminal": terminal, "realized_loss": _loss(truth, terminal, child is not None)},
                  "trace": str(replay.trace.relative_to(replay.output))}
        _json(replay.output / "decision.json", record)
        return record
    finally:
        replay.stop()


def run_planning(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = dict(zip((case[0] for case in CASES), pool.map(lambda case: _case(output, case), CASES), strict=True))
    direct = [cases[name] for name in ("balanced-pending-direct", "balanced-confirmed-direct")]
    checked = [cases[name] for name in ("balanced-pending-check", "balanced-confirmed-check")]
    two_state = compare(0.5, 0.9)
    same_load_cases = [case for name, case in cases.items() if name != "resource-budget"]
    limited = cases["resource-budget"]
    spike = cases["load-spike-after-check"]
    checks = {
        "a04_cost_examples_reproduce": isclose(two_state["costs"]["verify"], 3.0)
        and isclose(compare(0.5, 0.5)["costs"]["verify"], 7.0)
        and isclose(two_state["costs"]["rest"], 5.0)
        and isclose(compare(0.9, 0.9)["costs"]["backup"], 1.0),
        "same_legal_menu_and_final_public_state": len({encode(case["state"]) for case in same_load_cases}) == 1
        and len({encode(case["final_public"]) for case in cases.values()}) == 1
        and len({encode(case["legal"]) for case in cases.values()}) == 1,
        "same_state_pair_uses_same_posterior_and_world": all(
            a["pre_effect_prediction"]["prior_pending"] == b["pre_effect_prediction"]["prior_pending"]
            and a["scorer"]["truth"] == b["scorer"]["truth"] for a, b in zip(direct, checked)
        ),
        "actual_first_action_changes_after_history_swap": checked[0]["first"]["action"] == "verify"
        and cases["known-confirmed"]["first"]["action"] == "rest"
        and cases["known-pending"]["first"]["action"] == "backup",
        "only_first_action_commits_before_report_is_consumed": all(
            case["first_step_effects"] == 1 and "backup" not in case["first"]["receipt"]
            for case in (*checked, cases["misleading-sensor"])
        ),
        "branch_choice_uses_observed_report_even_when_wrong": cases["misleading-sensor"]["scorer"] == {
            "truth": PENDING, "actual_report_if_checked": CONFIRMED, "terminal": "rest", "realized_loss": 12
        },
        "closed_loop_cost_improves_against_direct_without_changing_trials": (
            sum(case["scorer"]["realized_loss"] for case in checked)
            < sum(case["scorer"]["realized_loss"] for case in direct)
        ),
        "evaluation_effects_do_not_appear_in_pre_effect_priors": all(
            not set(case["pre_effect_prediction"]["prior_effects"]) & {row["action_id"] for row in case["actual_effects"]}
            for case in cases.values()
        ),
        "observed_first_step_load_is_calibrated": all(
            row["first"]["prediction"]["load_after"] == row["first"]["actual"]["load_after"]
            for row in checked
        ),
        "predicted_load_can_change_policy_with_same_world_belief": (
            limited["pre_effect_prediction"]["prior_pending"] == checked[0]["pre_effect_prediction"]["prior_pending"]
            and limited["state"]["load"] > checked[0]["state"]["load"]
            and limited["pre_effect_prediction"]["branches"][PENDING]["admissible_terminal_actions"] == ["rest"]
            and limited["first"]["action"] == "rest"
        ),
        "observed_load_spike_blocks_followup_effect": (
            spike["first"]["action"] == "verify" and spike["followup"]["action"] == "rest"
            and spike["followup"]["planning"]["resource_recheck_held"] and len(spike["actual_effects"]) == 1
        ),
        "planning_budget_is_bounded": all(
            case["pre_effect_prediction"]["horizon"] <= 2
            and case["pre_effect_prediction"]["modeled_transitions"] <= 8
            and len(case["pre_effect_prediction"]["branches"]) <= 2 for case in cases.values()
        ),
    }
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "history", "mode", "first", "terminal", "actual_effects", "loss", "trials"))
        for name, row in cases.items():
            writer.writerow((name, row["history"], row["mode"], row["first"]["action"], row["scorer"]["terminal"],
                             len(row["actual_effects"]), row["scorer"]["realized_loss"], 1))
    result = {"passed": all(checks.values()), "checks": checks, "paired_trials": len(checked),
              "direct_total_loss": sum(case["scorer"]["realized_loss"] for case in direct),
              "short_branch_total_loss": sum(case["scorer"]["realized_loss"] for case in checked),
              "misleading_sensor_loss": cases["misleading-sensor"]["scorer"]["realized_loss"],
              "scope": "step_3_two_state_synthetic_counterfactual", "headlong_commit": PIN, "source": SOURCE}
    _json(output / "summary.json", result)
    return result
