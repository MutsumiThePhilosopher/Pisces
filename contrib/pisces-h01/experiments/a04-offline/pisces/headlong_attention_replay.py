"""Matched-headlong wake experiments for receipt-driven attention."""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

from .evidence import _json
from .headlong_cognition_replay import Frames, _tool, meeting_fixture
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .headlong_planning import CONFIRMED, PENDING
from .scenario import MONDAY, WEDNESDAY
from .storage import encode


ARMS = (
    ("routine-competition", 2, 2, "healthy", "receipt_competition"),
    ("overrun-competition", 6, 2, "healthy", "receipt_competition"),
    ("overrun-rule", 6, 2, "healthy", "rule"),
    ("current-load-competition", 2, 6, "healthy", "receipt_competition"),
    ("unreachable-source", 6, 2, "offline", "receipt_competition"),
)


def _work(frames, measured):
    return [
        frames.set("work:verify", _tool("calendar_checked", measured, calendar_result="confirmation_pending")),
        frames.set("work:backup", _tool("backup_draft_prepared", 1)),
    ]


def _case(output, definition):
    name, experience, current_load, health, mechanism = definition
    switches = {"attention": mechanism}
    replay = HeadlongReplay(output / name, cognition=True, wake_mechanisms=switches)
    frames = Frames()
    try:
        replay.start()
        _result(replay.inject("events", at=MONDAY, events=meeting_fixture(frames)))
        prior_effects = []
        for index in range(2):
            _result(replay.inject("events", at=WEDNESDAY + index + 1, events=_work(frames, experience)))
            history_plan = _result(replay.inject("plan"))
            history_receipt = _result(replay.inject("execute_plan", plan_id=history_plan["plan_id"], action="verify"))
            prior_effects.append(history_receipt["receipt"]["action_id"])
        _result(replay.inject("events", events=[
            *_work(frames, 2), frames.set("load", str(current_load)), frames.set("calendar", health)
        ]))
        final = frames.set("fixture-clock", "same attention wake", "observe")
        _result(replay.inject("event", event=final))
        snapshot = _result(replay.inject("plan", mechanisms=switches))
        before = replay.effect_counts()
        wake = replay.timer()
        after = replay.effect_counts()
        effects = after["effects"][len(before["effects"]):]
        report = {"arm": name, "public": snapshot["public"], "eligible": sorted(snapshot["actions"]), "final_public": final,
                  "actual_decision": wake["action"], "attention": wake.get("attention"),
                  "historical_effect_ids": prior_effects, "new_effects": effects,
                  "wake_source": wake["trigger"], "trace": str(replay.trace.relative_to(replay.output))}
        _json(replay.output / "decision.json", report)
        return report
    finally:
        replay.stop()


def _external_case(output, reports):
    name = "external-residual" if reports[0] == CONFIRMED else "external-control"
    bench = HeadlongReplay(output / name)
    frames = Frames()
    try:
        bench.start()
        _result(bench.inject("events", at=MONDAY, events=meeting_fixture(frames)))
        for index, observed in enumerate((PENDING, PENDING, *reports)):
            tools = [
                frames.set("work:verify", _tool("calendar_checked", 2 if observed == PENDING else 3,
                                                  calendar_result=observed)),
                frames.set("work:backup", _tool("backup_draft_prepared", 1)),
            ]
            _result(bench.inject("events", at=WEDNESDAY + index + 1, events=tools))
            previous = _result(bench.inject("plan", mechanisms={"prediction": "receipt_calibrated"}))
            _result(bench.inject("execute_plan", plan_id=previous["plan_id"], action="verify"))
        _result(bench.inject("events", events=_work(frames, 2)))
        final = frames.set("fixture-clock", "same public surprise probe", "observe")
        _result(bench.inject("event", event=final))
        proposal = _result(bench.inject("plan", mechanisms={"attention": "receipt_competition"},
                                       broadcast="recent_memory"))
        before = bench.effect_counts()
        applied = _result(bench.inject("execute_plan", plan_id=proposal["plan_id"], action=proposal["baseline"]))
        new = bench.effect_counts()["effects"][len(before["effects"]):]
        result = {"public": proposal["public"], "final_public": final, "eligible": sorted(proposal["actions"]),
                  "actual_decision": applied["action"], "attention": applied["attention"], "new_effects": new}
        _json(bench.output / "decision.json", result)
        return result
    finally:
        bench.stop()


def run_attention(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = dict(zip((arm[0] for arm in ARMS), pool.map(lambda arm: _case(output, arm), ARMS), strict=True))
        low, high = pool.map(lambda reports: _external_case(output, reports), ((PENDING, PENDING), (CONFIRMED, CONFIRMED)))
    routine, overrun, control, current, offline = (results[arm[0]] for arm in ARMS)
    checks = {
        "same_final_frame_and_legal_menu_in_history_comparison": len({
            encode((arm["public"], arm["final_public"], arm["eligible"])) for arm in (routine, overrun, control)
        }) == 1,
        "past_measured_overrun_changes_autonomous_wake": (
            routine["actual_decision"] == "verify" and overrun["actual_decision"] == "rest"
            and len(routine["new_effects"]) == 2 and not overrun["new_effects"]
        ),
        "rule_control_uses_the_same_history_and_continues": control["actual_decision"] == "verify"
        and len(control["new_effects"]) == 2,
        "current_resource_change_competes_separately_from_history": (
            current["attention"]["contributors"]["resource"]["historical_error"] ==
            routine["attention"]["contributors"]["resource"]["historical_error"]
            and current["actual_decision"] == "rest" and not current["new_effects"]
        ),
        "attention_cannot_reopen_an_ineligible_source": "verify" not in offline["eligible"] and not offline["new_effects"],
        "only_prior_verified_effects_enter_the_broadcast": all(
            set(row["effect_id"] for row in arm["attention"]["history"]) <= set(arm["historical_effect_ids"])
            for arm in (routine, overrun, current, offline)
        ),
        "external_forecast_error_can_change_choice_at_matched_load_and_final_frame": (
            all(low[key] == high[key] for key in ("public", "final_public", "eligible"))
            and low["attention"]["contributors"]["resource"] == high["attention"]["contributors"]["resource"]
            and low["attention"]["contributors"]["external"]["usable_receipts"] == 2
            and high["attention"]["contributors"]["external"]["usable_receipts"] == 2
            and low["actual_decision"] == "review" and high["actual_decision"] == "verify"
            and len(low["new_effects"]) == 1 and len(high["new_effects"]) == 2
        ),
        "all_actual_choices_were_headlong_timer_wakes": all(
            arm["wake_source"] == "monolith-wake" for arm in results.values()
        ),
    }
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "wake_opportunities", "choice", "effects", "resource_error"))
        for name, row in results.items():
            broadcast = row["attention"] or {}
            writer.writerow((name, 1, row["actual_decision"], len(row["new_effects"]),
                             broadcast.get("contributors", {}).get("resource", {}).get("historical_error")))
        for name, arm in (("external-control", low), ("external-residual", high)):
            writer.writerow((name, 0, arm["actual_decision"], len(arm["new_effects"]),
                             arm["attention"]["contributors"]["resource"]["historical_error"]))
    summary = {"passed": all(checks.values()), "checks": checks, "timer_arms": len(results), "wakes_per_timer_arm": 1,
               "external_residual_arms": 2,
               "scope": "step_3_synthetic_receipt_and_resource_attention", "headlong_commit": PIN, "source": SOURCE}
    _json(output / "summary.json", summary)
    return summary
