"""Same-final-frame and reversal controls for Headlong shadow experience."""

from concurrent.futures import ThreadPoolExecutor
import csv

from .evidence import _json
from .headlong_cognition_replay import Frames, meeting_fixture, _tool
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .scenario import MONDAY, WEDNESDAY
from .storage import encode


ARMS = (("costly-feedback", 5, "feedback"), ("cheap-feedback", 1, "feedback"),
        ("costly-frozen", 5, "feedback_frozen"), ("costly-rule", 5, "rule"))


def _execute(bench, proposal):
    return _result(bench.inject("execute_plan", plan_id=proposal["plan_id"], action=proposal["baseline"]))


def _fixture(frames, cost):
    return [frames.set("work:verify", _tool("calendar_checked", cost, calendar_result="confirmed")),
            frames.set("work:review", _tool("memory_reopened", 1))]


def _practice(bench, frames, cost, verify_retry=False):
    _result(bench.inject("events", at=WEDNESDAY + frames.seq, events=_fixture(frames, cost)))
    proposal = _result(bench.inject("plan"))
    result = _execute(bench, proposal)
    if verify_retry:
        assert _execute(bench, proposal) == result
        assert _execute(bench, _result(bench.inject("plan")))["receipt"]["action_id"] == result["receipt"]["action_id"]
    return result["receipt"]["action_id"]


def _probe(bench, frames, mechanisms):
    _result(bench.inject("events", events=_fixture(frames, 2)))
    final = frames.set("fixture-clock", "same shadow experience probe", "observe")
    _result(bench.inject("event", at=WEDNESDAY + frames.seq, event=final))
    proposal = _result(bench.inject("plan", mechanisms=mechanisms))
    before = bench.effect_counts()
    result = bench.timer()
    after = bench.effect_counts()
    return {"public": proposal["public"], "final": final, "menu": sorted(proposal["actions"]),
            "proposal": proposal, "selected": result["action"], "receipt": result["receipt"],
            "wake_source": result["trigger"], "effects": after["effects"][len(before["effects"]):]}


def _experience(bench, operation, generation=None):
    return bench.inject("experience", operation=operation, generation=generation)


def _case(output, arm):
    name, cost, mode = arm
    mechanisms = {"experience": mode}
    bench = HeadlongReplay(output / name, cognition=True, wake_mechanisms=mechanisms, experience_replay=True)
    frames = Frames()
    try:
        bench.start()
        _result(bench.inject("events", at=MONDAY, events=meeting_fixture(frames)))
        first = _practice(bench, frames, cost, verify_retry=True)
        insufficient = _result(_experience(bench, "stage"))
        rejected = _experience(bench, "promote", insufficient["generation"])
        second = _practice(bench, frames, cost)
        candidate = _result(_experience(bench, "stage"))
        shadow = _result(bench.inject("plan", mechanisms=mechanisms))
        activation = _result(_experience(bench, "promote", candidate["generation"]))
        probe = _probe(bench, frames, mechanisms)
        result = {"arm": name, "practice_ids": [first, second], "insufficient": insufficient, "rejected": rejected,
                  "candidate": candidate, "shadow_choice": shadow["baseline"], "activation": activation, "probe": probe}
        if name == "costly-feedback":
            original = candidate["generation"]
            reversal_ids = [_practice(bench, frames, 1) for _ in range(2)]
            reversal = _result(_experience(bench, "stage"))
            pre_activation = _result(bench.inject("plan", mechanisms=mechanisms))
            _result(_experience(bench, "promote", reversal["generation"]))
            superseded = bench.inject("execute_plan", plan_id=pre_activation["plan_id"], action=pre_activation["baseline"])
            reversed_probe = _probe(bench, frames, mechanisms)
            rollback = _result(_experience(bench, "rollback", reversal["generation"]))
            rolled_back = _probe(bench, frames, mechanisms)
            old_promotion = _experience(bench, "promote", reversal["generation"])
            _result(bench.inject("events", events=[frames.set("meeting", "", "withdraw"),
                                                    frames.set("work:review", _tool("memory_reopened", 1))]))
            neighbor_plan = _result(bench.inject("plan", mechanisms=mechanisms))
            neighbor_rule = _result(bench.inject("plan"))
            before_neighbor = bench.effect_counts()
            neighbor = _execute(bench, neighbor_plan)
            neighbor_effects = bench.effect_counts()["effects"][len(before_neighbor["effects"]):]
            result["reversal"] = {"ids": reversal_ids, "generation": reversal, "old": original,
                                  "superseded": superseded, "reversed": reversed_probe, "rollback": rollback,
                                  "rolled_back": rolled_back, "old_promotion": old_promotion,
                                  "neighbor": neighbor, "neighbor_rule": neighbor_rule["baseline"],
                                  "neighbor_effects": neighbor_effects}
        _json(bench.output / "experience.json", result)
        return result
    finally:
        bench.stop()


def run_experience(output):
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        arms = list(pool.map(lambda arm: _case(output, arm), ARMS))
    probes = [arm["probe"] for arm in arms]
    reversal = arms[0]["reversal"]
    checks = {
        "matched_public_frames_and_legal_menus": len({encode((p["public"], p["final"], p["menu"])) for p in probes}) == 1,
        "retry_deduplicated_and_insufficient_feedback_rejected": all(
            len(arm["insufficient"]["evidence"]) == 1 and arm["rejected"]["status"] == "rejected" for arm in arms),
        "staged_candidates_cite_only_prior_committed_effects": all(
            [row["effect_id"] for row in arm["candidate"]["evidence"]] == arm["practice_ids"]
            and max(row["effect_cursor"] for row in arm["candidate"]["evidence"]) <= arm["candidate"]["cutoff"] for arm in arms),
        "staging_alone_leaves_actual_policy_unchanged": all(arm["shadow_choice"] == "verify" for arm in arms),
        "feedback_and_fixed_controls_change_actual_choices_as_expected": [p["selected"] for p in probes] == [
            "review", "verify", "verify", "verify"],
        "initial_and_reversal_wakes_commit_one_effect_each": all(
            len(p["effects"]) == 1 and p["wake_source"] == "monolith-wake"
            and p["effects"][0]["action_id"] == p["receipt"]["action_id"]
            and p["effects"][0]["subject"] == "work:" + p["selected"]
            for p in (*probes, reversal["reversed"], reversal["rolled_back"])),
        "fresh_feedback_reverses_and_rollback_restores": (
            reversal["generation"]["previous"] == reversal["old"]
            and [row["effect_id"] for row in reversal["generation"]["evidence"]] == reversal["ids"]
            and reversal["reversed"]["selected"] == "verify" and reversal["rollback"]["generation"] == reversal["old"]
            and reversal["rolled_back"]["selected"] == "review"),
        "stale_plan_and_old_promotion_rejected_after_release_change": all(
            reversal[key]["status"] == "rejected" for key in ("superseded", "old_promotion")),
        "neighboring_work_is_unaffected": reversal["neighbor"]["action"] == reversal["neighbor_rule"] == "review"
        and not reversal["neighbor"]["experience"]["applied"]
        and [e["action_id"] for e in reversal["neighbor_effects"]] == [reversal["neighbor"]["receipt"]["action_id"]],
    }
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "decision_opportunities", "selected", "committed_effects"))
        for name, probe in [*((arm["arm"], arm["probe"]) for arm in arms),
                            ("reversed", reversal["reversed"]), ("rolled-back", reversal["rolled_back"])]:
            writer.writerow((name, 1, probe["selected"], len(probe["effects"])))
    summary = {"passed": all(checks.values()), "checks": checks, "initial_arms": len(arms),
               "wake_opportunities": 6, "neighbor_opportunities": 1, "practice_opportunities": 10,
               "scope": "step_3_synthetic_scoped_feedback", "source": SOURCE, "headlong_commit": PIN}
    _json(output / "summary.json", summary)
    return summary
