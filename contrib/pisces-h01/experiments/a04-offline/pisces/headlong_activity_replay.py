"""Native quiet-period activity and pending-intent recovery controls."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep, time

from .evidence import _json
from .headlong_cognition_replay import Frames, meeting_fixture
from .headlong_planning import CONFIRMED, PENDING
from .headlong_planning_replay import _calibration, _receipt_fixture
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .scenario import MONDAY, WEDNESDAY
from .storage import encode


QUIET = (("linked", ("red", "observed"), "quiet"), ("single", ("blue", "observed"), "quiet"),
         ("noise", ("red", "noise"), "quiet"), ("unavailable", ("red", "unavailable"), "quiet"),
         ("fixed", ("red", "observed"), "fixed"), ("disabled", ("red", "observed"), "disabled"))
RECOVERY = tuple((cut, arm) for cut in ("before-effect", "after-receipt", "lost-receipt")
                 for arm in ("continuous", "cold", "historical-text"))


def _quiet_case(output, definition):
    name, (cue, quality), mode = definition
    frames = Frames()
    bench = HeadlongReplay(output / name, cognition=mode == "fixed", quiet_replay=mode == "quiet")
    try:
        bench.start()
        initial = [{**event, "kind": "observe"} if event["subject_ref"] == "meeting" else event
                   for event in meeting_fixture(frames)]
        _result(bench.inject("events", at=MONDAY, events=initial))
        view = _result(bench.inject("plan"))
        before = bench.effect_counts()
        episodes = [frames.set("episode:other", encode({"cue": cue, "result": quality}), "observe"),
                    frames.set("episode:current", encode({"cue": "red", "result": quality}), "observe")]
        final = frames.set("fixture-clock", "quiet period begins", "observe")
        ingress_row = bench.inject("events", events=[*episodes, final])
        ingress = _result(ingress_row)
        start = monotonic()
        if mode == "fixed":
            bench.schedule_wake(delay=4)
        sleep(max(0, 8 - (monotonic() - start)))
        rows = bench._read()
        wakes = [row for row in rows if row.get("status") == "woke"]
        boundary = next(index for index, row in enumerate(rows) if row.get("type") == "pisces-input"
                        and row.get("command_id") == ingress_row["command_id"])
        quiet_interval = not any(row.get("type") == "pisces-input" for row in rows[boundary + 1:])
        after = bench.effect_counts()
        result = {"arm": name, "public": view["public"], "menu": sorted(view["actions"]), "final": final,
                  "observation_seconds": round(monotonic() - start, 3), "armed_by_thinker": ingress.get("armed_at"),
                  "wakes": wakes, "quiet_interval": quiet_interval, "effects": after["effects"][len(before["effects"]):],
                  "receipts": after["receipts"] - before["receipts"]}
        _json(bench.output / "quiet.json", result)
        return result
    finally:
        bench.stop()


def run_quiet(output):
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda case: _quiet_case(output, case), QUIET))
    dynamic, fixed, disabled = results[:4], results[4], results[5]
    checks = {
        "equal_final_frames_and_menus": len({encode((r["public"], r["menu"], r["final"])) for r in results}) == 1,
        "endogenous_wakes_once_per_span": all(r["armed_by_thinker"] and len(r["wakes"]) == 1 for r in dynamic),
        "history_changes_actual_activity": [[w["action"] for w in r["wakes"]] for r in dynamic] == [
            ["associate"], ["review"], ["rest"], ["rest"]],
        "native_controls_and_no_external_input": (
            not fixed["armed_by_thinker"] and [w["action"] for w in fixed["wakes"]] == ["review"]
            and not disabled["wakes"] and all(r["quiet_interval"] for r in results)
            and all(w["trigger"] == "monolith-wake" for r in results for w in r["wakes"])),
        "only_expected_effects_and_receipts": [[e["subject"] for e in r["effects"]] for r in results]
        == [["work:associate"], ["work:review"], [], [], ["work:review"], []]
        and all(len(r["effects"]) == r["receipts"] for r in results),
    }
    report = {"passed": all(checks.values()), "checks": checks, "opportunities": len(results),
              "scored_seconds_per_arm": 8, "choices": sum(len(r["wakes"]) for r in results),
              "effects": sum(len(r["effects"]) for r in results), "headlong_commit": PIN, "source": SOURCE,
              "scope": "step_4_synthetic_quiet_period"}
    _json(output / "summary.json", report)
    return report


def _execute(bench, plan):
    return _result(bench.inject("execute_plan", plan_id=plan["plan_id"], action=plan["baseline"]))


def _setup(bench, frames):
    _result(bench.inject("events", at=MONDAY, events=meeting_fixture(frames)))
    for index, label in enumerate((CONFIRMED, PENDING)):
        _result(bench.inject("events", at=WEDNESDAY + index, events=_receipt_fixture(frames, label)))
        _execute(bench, _result(bench.inject("plan")))
    _result(bench.inject("events", events=[*_receipt_fixture(frames, PENDING),
                                          frames.set("calendar:calibration", encode(_calibration()))]))
    return _result(bench.inject("plan", mechanisms={"planning": "short_branch", "prediction": "receipt_calibrated"}))


def _text_control(output, public, original_id, cut):
    text_only = HeadlongReplay(output)
    frame = Frames()
    try:
        text_only.start()
        snapshot = [*meeting_fixture(frame), frame.set("transcript", encode({"public": public, "plan": original_id,
                     "next": "verify" if cut == "before-effect" else "backup", "history": cut}), "observe")]
        _result(text_only.inject("events", at=public["clock"], events=snapshot))
        if cut == "before-effect":
            result = text_only.inject("execute_plan", plan_id=original_id, action="verify")
        else:
            result = text_only.inject("plan_followup", parent_plan_id=original_id)
        return {"result": result, "counts": text_only.effect_counts()}
    finally:
        text_only.stop()


def _recovery_case(output, definition):
    cut, arm = definition
    bench = HeadlongReplay(output / f"{cut}-{arm}", recovery_replay=True)
    try:
        initial = bench.start()
        proposal = _setup(bench, Frames())
        assert proposal["baseline"] == "verify"
        before = bench.effect_counts()
        first = None
        if cut == "after-receipt":
            first = _execute(bench, proposal)
        elif cut == "lost-receipt":
            armed = bench.inject("execute_plan", plan_id=proposal["plan_id"], action="verify", fault="after-effect",
                                 stop_at_fault=True)
            assert armed["status"] == "fault-armed"
            deadline = monotonic() + 10
            while len(bench.effect_counts()["effects"]) == len(before["effects"]) and monotonic() < deadline:
                sleep(0.1)
        cut_counts = bench.effect_counts()
        stopped = None
        resumed = None
        if arm == "historical-text":
            outcome = _text_control(bench.output / "text-only", proposal["public"], proposal["plan_id"], cut)
            record = {"cut": cut, "arm": arm, "before": before, "at_cut": cut_counts, "text_control": outcome,
                      "continuation": False}
        else:
            if arm == "cold":
                bench.stop()
                stopped = time()
                sleep(0.4)
                resumed = bench.start()
            if first is None:
                first = _execute(bench, proposal)
            child = _result(bench.inject("plan_followup", parent_plan_id=proposal["plan_id"]))
            applied = _execute(bench, child)
            repeated = _execute(bench, child)
            counts = bench.effect_counts()
            record = {"cut": cut, "arm": arm, "before": before, "at_cut": cut_counts, "after": counts,
                      "effects": counts["effects"][len(before["effects"]):], "first": first, "followup": applied,
                      "idempotent_retry": repeated == applied, "continuation": applied["action"] == "backup",
                      "dispatcher_gap": {"stopped_wall_time": stopped, "first_observation": resumed["read_at"],
                                         "old_boot": initial["boot"], "new_boot": resumed["boot"]} if resumed else None}
        _json(bench.output / "recovery.json", record)
        return record
    finally:
        bench.stop()


def run_recovery(output):
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda case: _recovery_case(output, case), RECOVERY))
    authenticated = [r for r in results if r["arm"] != "historical-text"]
    text_controls = [r for r in results if r["arm"] == "historical-text"]
    cuts = {"before-effect": (0, 0), "after-receipt": (1, 1), "lost-receipt": (1, 0)}
    checks = {
        "all_fault_boundaries_reached": all((len(r["at_cut"]["effects"]) - len(r["before"]["effects"]),
                                             r["at_cut"]["receipts"] - r["before"]["receipts"]) == cuts[r["cut"]]
                                            for r in results),
        "continuous_and_cold_resume_frozen_intent": all(r["continuation"] and r["idempotent_retry"]
                                                        for r in authenticated),
        "effect_and_receipt_each_once": all(
            [e["subject"] for e in r["effects"]] == ["work:verify", "work:backup"]
            and [e["action_id"] for e in r["effects"]] == [r["first"]["receipt"]["action_id"],
                                                            r["followup"]["receipt"]["action_id"]]
            and r["after"]["receipts"] - r["before"]["receipts"] == 2 for r in authenticated),
        "cold_runs_have_observation_gap": all(r["dispatcher_gap"]["new_boot"] != r["dispatcher_gap"]["old_boot"]
                                                for r in authenticated if r["arm"] == "cold"),
        "history_text_cannot_authorize_pending_action": all(r["text_control"]["result"]["status"] == "rejected"
                                                            and not r["text_control"]["counts"]["effects"] for r in text_controls),
    }
    report = {"passed": all(checks.values()), "checks": checks, "opportunities": len(results),
              "completed_by_arm": {arm: sum(r["continuation"] for r in results if r["arm"] == arm)
                                   for arm in ("continuous", "cold", "historical-text")},
              "headlong_commit": PIN, "source": SOURCE, "scope": "step_4_synthetic_dispatcher_recovery"}
    _json(output / "summary.json", report)
    return report
