"""Step 1 replay of the overdue-meeting example on Headlong."""

import json
from pathlib import Path
import subprocess

from .evidence import _json
from .headlong_replay import HeadlongReplay, PIN, SOURCE, _result
from .scenario import MONDAY, WEDNESDAY
from .storage import encode


class Frames:
    def __init__(self):
        self.seq = 0

    def set(self, subject, value, kind="set"):
        self.seq += 1
        return {"event_id": f"workbench-{self.seq}", "source": "synthetic-workbench", "seq": self.seq,
                "kind": kind, "subject_ref": subject, "value": value}


def _tool(observation, cost, **details):
    return encode({"observation": observation, "load_delta": cost, **details})


def meeting_fixture(frames):
    return [
        frames.set("calendar", "healthy"), frames.set("memo", "Last time, a backup agenda helped."),
        frames.set("load", "2"),
        frames.set("meeting", encode({"status": "pending", "expected_at": WEDNESDAY})),
        frames.set("work:continue", _tool("agenda_prepared", 1)),
        frames.set("work:verify", _tool("calendar_checked", 2, calendar_result="confirmation_pending")),
        frames.set("work:backup", _tool("backup_draft_prepared", 1)),
        frames.set("work:review", _tool("memory_reopened", 1)),
        frames.set("work:associate", _tool("association_recorded", 1)),
    ]


def _model(replay, planned):
    shell = replay.root / "integrations" / "headlong" / "llm-chatgpt"
    prompt = {"public": planned["public"], "available_actions": list(planned["actions"])}
    guidance = ("Select a single available action. If a pending meeting confirmation is overdue "
                "and its calendar source is healthy, verify it before relying on an old memo. "
                "Return only a JSON object with exactly one field, action.")
    return subprocess.Popen(
        ["bash", str(shell), "-t", "80", "-s", guidance, encode(prompt)],
        cwd=replay.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )


def _model_action(process, planned):
    try:
        out, error = process.communicate(timeout=75)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise RuntimeError("ChatGPT cognition decision timed out") from None
    if process.returncode:
        raise RuntimeError(f"Headlong ChatGPT adapter failed: {error.strip()[-700:]}")
    try:
        response = json.loads(out)
    except ValueError:
        return {"accepted": False, "reason": "invalid JSON", "raw": out[:1024]}
    if (not isinstance(response, dict) or set(response) != {"action"} or not isinstance(response["action"], str)
            or response["action"] not in planned["actions"]):
        return {"accepted": False, "reason": "outside legal candidates", "raw": out[:1024]}
    return {"accepted": True, **response}


def _execute(replay, planned, action=None, origin="deterministic_rule"):
    return replay.inject("execute_plan", plan_id=planned["plan_id"], action=action or planned["baseline"], origin=origin)


def run_cognition(output: Path, *, chatgpt=False):
    replay = HeadlongReplay(output, cognition=True)
    frames = Frames()
    checks, decisions = {}, {}
    model_process = None
    try:
        replay.start()
        _result(replay.inject("events", at=MONDAY, events=meeting_fixture(frames)))
        future = _result(replay.inject("plan"))
        decisions["upcoming"] = _result(_execute(replay, future))
        checks["continues_before_the_deadline"] = decisions["upcoming"]["action"] == "continue"

        expected = _result(replay.inject("plan", at=WEDNESDAY + 1))
        if chatgpt:
            model_process = _model(replay, expected)
        pending_during_input = model_process is not None and model_process.poll() is None
        _result(replay.inject("event", event=frames.set("noise", "Unrelated noise.")))
        reply = _model_action(model_process, expected) if model_process else {
            "accepted": True, "action": expected["baseline"], "provider": "deterministic_fixture"
        }
        _json(replay.output / "model.json", {**reply, "requested": chatgpt,
                                            "input_accepted_while_pending": pending_during_input})
        origin = "chatgpt" if chatgpt and reply["accepted"] else "deterministic_rule"
        selected = reply.get("action", expected["baseline"])
        decisions["overdue"] = _result(_execute(replay, expected, selected, origin))
        check = decisions["overdue"]
        checks["unrelated_change_keeps_plan_usable"] = (
            check["dependencies"] == expected["dependencies"] and (not chatgpt or pending_during_input)
        )
        checks["overdue_checks_calendar_and_prepares_backup"] = (
            check["action"] == "verify" and check["receipt"].get("calendar_result") == "confirmation_pending"
            and check["receipt"].get("backup", {}).get("observation") == "backup_draft_prepared"
        )
        if chatgpt:
            checks["authenticated_model_returns_valid_plan"] = reply["accepted"] and check["origin"] == "chatgpt"
        checks["outcome_and_load_follow_persisted_prediction"] = check["match"]

        priority = _result(replay.inject("plan", broadcast="recent_memory"))
        decisions["broadcast"] = _result(_execute(replay, priority))
        checks["broadcast_changes_executed_choice"] = (
            priority["public"] == expected["public"] and priority["dependencies"] == expected["dependencies"]
            and set(priority["actions"]) == set(expected["actions"])
            and check["actual"]["observation"] == "calendar_checked"
            and decisions["broadcast"]["action"] == "review"
            and decisions["broadcast"]["receipt"]["observation"] == "memory_reopened"
        )

        obsolete = _result(replay.inject("plan"))
        before = replay.effect_counts()
        _result(replay.inject("event", event=frames.set("calendar", "offline")))
        late = _execute(replay, obsolete)
        checks["related_change_rejects_pending_choice"] = late["status"] == "rejected" and replay.effect_counts() == before
        offline = _result(replay.inject("plan"))
        decisions["offline"] = _result(_execute(replay, offline))
        checks["offline_source_remains_unknown"] = (
            decisions["offline"]["action"] == "rest" and decisions["offline"]["calendar_claim"] == "unknown"
            and replay.effect_counts() == before
        )

        _result(replay.inject("event", event=frames.set("meeting", "", "withdraw")))
        quiet = _result(replay.inject("plan"))
        decisions["quiet"] = _result(_execute(replay, quiet, "associate"))
        checks["quiet_period_can_revisit_experience"] = (
            quiet["public"]["meeting"] is None and decisions["quiet"]["action"] == "associate"
            and decisions["quiet"]["receipt"]["observation"] == "association_recorded"
        )
        decisions["scheduled_quiet"] = replay.timer()
        checks["native_wake_revisits_an_old_note"] = (
            decisions["scheduled_quiet"]["action"] == "review"
            and decisions["scheduled_quiet"]["actual"]["observation"] == "memory_reopened"
        )
        before_rest = replay.effect_counts()
        _result(replay.inject("event", event=frames.set("load", "6")))
        decisions["scheduled_at_high_load"] = replay.timer()
        checks["resource_pressure_changes_next_wake_to_rest"] = (
            decisions["scheduled_at_high_load"]["action"] == "rest" and replay.effect_counts() == before_rest
        )
        _json(replay.output / "context.json", replay.context())
        _json(replay.output / "decisions.json", decisions)
        _json(replay.output / "failure.json", {"step": "source changes during a pending plan", "received": late,
                                               "effects_before": before, "effect_replayed": False})
    finally:
        if model_process and model_process.poll() is None:
            model_process.kill()
            model_process.communicate()
        replay.stop()
    result = {"passed": all(checks.values()), "checks": checks, "headlong_commit": PIN, "source": SOURCE,
              "scope": "step_1_synthetic_workbench", "model": "sign_in_with_chatgpt" if chatgpt else "deterministic_rule",
              "trajectory": str(replay.trace.relative_to(replay.output))}
    _json(replay.output / "summary.json", result)
    return result
