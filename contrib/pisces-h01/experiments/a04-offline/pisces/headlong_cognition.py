"""Structured Headlong cognition for the synthetic meeting workbench."""

from contextlib import closing
import json
from time import time
from uuid import uuid4

from .control import Denied
from .headlong_attention import rank, recent_errors
from .headlong_contract import Candidate, Evidence, Prediction, SCOPE, VERSION, version
from .headlong_forecast import observations, record_result
from .headlong_planning import ACTIONS as PLANNING_ACTIONS, evaluate
from . import headlong_experience as experience, headlong_mechanisms as mechanisms
from .storage import database, digest, encode


OBJECTS = ("meeting", "calendar", "memo", "load")


def _table(runtime):
    runtime.db.executescript("""
        CREATE TABLE IF NOT EXISTS headlong_plan (
            plan_id TEXT PRIMARY KEY, plan TEXT NOT NULL, action TEXT, result TEXT
        );
        CREATE TABLE IF NOT EXISTS headlong_observation (
            effect_id TEXT PRIMARY KEY, condition TEXT NOT NULL, outcome TEXT NOT NULL,
            load_delta INTEGER NOT NULL, effect_cursor INTEGER NOT NULL, first_load_delta INTEGER
        );
        CREATE INDEX IF NOT EXISTS headlong_observation_context ON headlong_observation(condition,effect_cursor);
    """)
    columns = {item["name"] for item in runtime.db.execute("PRAGMA table_info(headlong_observation)")}
    if "first_load_delta" not in columns:
        runtime.db.execute("ALTER TABLE headlong_observation ADD COLUMN first_load_delta INTEGER")


def _visible(runtime):
    objects = runtime.state["objects"]
    versions = {subject: objects.get(subject, {}).get("rev") for subject in OBJECTS}
    values = {subject: objects[subject]["value"] for subject in OBJECTS
              if subject in objects and not objects[subject]["withdrawn"]}
    meeting = json.loads(values.get("meeting", "null"))
    now = runtime.schedule_clock()
    source = values.get("calendar", "unknown")
    due = bool(meeting and now >= meeting["expected_at"] and meeting["status"] == "pending")
    public = {"clock": now, "meeting": meeting, "overdue": due, "calendar_source": source,
              "memo": values.get("memo"), "load": int(values.get("load", 0))}
    return public, versions


def _evidence(runtime):
    objects = runtime.state["objects"]
    return [Evidence(name, objects[name]["rev"], objects[name]["event_id"]).to_wire()
            for name in OBJECTS if name in objects]


def _sensor(runtime):
    name = "calendar:calibration"
    item = runtime.state["objects"].get(name)
    if item is None:
        return None, None
    reference = Evidence(name, item["rev"], item["event_id"]).to_wire()
    return (None if item["withdrawn"] else json.loads(item["value"])), reference


def plan(runtime, broadcast=None, overrides=None):
    if broadcast not in (None, "recent_memory"):
        raise ValueError("unknown synthetic broadcast")
    config = mechanisms.configuration(overrides)
    _table(runtime)
    runtime.drain()
    public, dependencies = _visible(runtime)
    visible = mechanisms.project(public, config["experience"])
    eligible = mechanisms.eligible(visible)
    mode = config["planning"]
    uses_branches = mode != mechanisms.RULE and "verify" in eligible
    if uses_branches:
        eligible = dict.fromkeys(PLANNING_ACTIONS, 0)
    prediction = config["prediction"]
    forecasts = {
        action: mechanisms.predict(visible, action, prediction,
                                   observations(runtime, visible, action) if prediction == "receipt_calibrated" else ())
        for action in eligible
    }
    scores = mechanisms.attend(eligible, forecasts, broadcast, config["attention"])
    attention = None
    if config["attention"] == "receipt_competition":
        scores, attention = rank(visible, scores, forecasts, recent_errors(runtime, eligible))
    baseline = max(scores, key=scores.get)
    selected_plan = None
    if uses_branches:
        calibration, reference = _sensor(runtime)
        shadow = forecasts["verify"].shadow or {}
        verify_delta = shadow.get("mean_first_load_delta")
        backup_delta = forecasts["backup"].load_after - visible["load"]
        selected_plan = evaluate(shadow.get("outcome_probabilities"), calibration, mode, visible["load"],
                                 verify_delta=verify_delta, backup_delta=backup_delta)
        if verify_delta is not None:
            forecasts["verify"] = Prediction(forecasts["verify"].observation, visible["load"] + verify_delta, shadow)
        selected_plan["sensor_evidence"] = reference
        selected_plan["prior_effects"] = shadow.get("evidence", [])
        baseline = selected_plan["selected"]
    experience_mode = config["experience"]
    learned = None
    if not uses_branches and experience_mode in ("feedback", "feedback_frozen"):
        baseline, learned = experience.select(runtime, visible, eligible, baseline, experience_mode)
    candidates = {}
    for action, weight in scores.items():
        tool = runtime.state["objects"].get("work:" + action)
        if action != "rest" and (tool is None or tool["withdrawn"]):
            raise Denied("缺少已批准的模拟工作台动作")
        follow_up = runtime.state["objects"].get("work:backup") if action == "verify" else None
        if action == "verify" and (follow_up is None or follow_up["withdrawn"]):
            raise Denied("缺少模拟备选草稿")
        candidates[action] = Candidate(weight, forecasts[action], tool["rev"] if tool else None,
                                       follow_up["rev"] if follow_up else None).to_wire()
    item = {"contract_version": VERSION, "plan_id": uuid4().hex, "public": visible,
            "decision_state": {"cursor": runtime.cursor, "observed_at": public["clock"], "evidence": _evidence(runtime)},
            "mechanisms": config, "dependencies": dependencies, "broadcast": broadcast,
            "actions": candidates, "baseline": baseline, "scope": SCOPE,
            "epoch": runtime.control.status()["epoch"], "expires_at": time() + 120}
    if selected_plan is not None:
        item["planning"] = selected_plan
    if attention is not None:
        item["attention"] = attention
    if learned is not None:
        item["experience"] = learned
    runtime.db.execute("INSERT INTO headlong_plan VALUES (?, ?, NULL, NULL)", (item["plan_id"], encode(item)))
    return item


def _perform(runtime, tool, revision, *, crash=None, on_fault=None):
    intent = runtime.prepare("work:" + tool, revision)
    if crash is not None:
        on_fault()
    runtime.execute(intent["action_id"], crash=crash)
    with closing(database(runtime.control.path)) as broker:
        row = broker.execute("SELECT revision,content FROM virtual_files WHERE subject=?", ("work:" + tool,)).fetchone()
    if row is None or row["revision"] != revision:
        raise RuntimeError("模拟效果与工作台当前版本不一致")
    return {**json.loads(row["content"]), "action_id": intent["action_id"]}


def _revalidate(runtime, proposal):
    runtime.drain()
    current, dependencies = _visible(runtime)
    policy = runtime.control.status()
    earlier = proposal.get("decision_state")
    if (proposal["dependencies"] != dependencies or (earlier and earlier["evidence"] != _evidence(runtime))
            or current["overdue"] != proposal["public"]["overdue"]
            or policy["epoch"] != proposal["epoch"] or policy["mode"] != "active" or runtime.gaps()
            or time() >= proposal["expires_at"]):
        raise Denied("认知计划的相关证据、许可或期限已变化")
    if proposal.get("planning") and proposal["planning"]["sensor_evidence"] != _sensor(runtime)[1]:
        raise Denied("传感器校准版本已变化")
    learned = proposal.get("experience")
    if learned and learned["mode"] == "feedback" and learned["revision"] != experience.active(runtime.db)["revision"]:
        raise Denied("经验启用状态已变化")
    return dependencies


def followup(runtime, parent_id):
    _table(runtime)
    row = runtime.db.execute("SELECT plan,result FROM headlong_plan WHERE plan_id=?", (parent_id,)).fetchone()
    if row is None or row["result"] is None:
        raise Denied("没有已核销的查证回执")
    plan = json.loads(row["plan"])
    fetched = json.loads(row["result"])
    version(plan)
    version(fetched)
    chart = plan.get("planning")
    if not chart or chart["selected"] != "verify" or fetched["action"] != "verify":
        raise Denied("计划没有查证分支")
    _revalidate(runtime, plan)
    observed = fetched["receipt"].get("calendar_result")
    branch = chart["branches"].get(observed)
    if branch is None:
        raise Denied("查证结果不可见或超出分支覆盖")
    action = branch["followup"]
    resource = chart["resource"]
    actual_load = fetched["actual"]["load_after"]
    limit_reached = action == "backup" and actual_load + resource["backup_delta"] > resource["limit"]
    if limit_reached:
        action = "rest"
    child_id = digest(encode({"headlong_followup": parent_id}))
    candidate = dict(plan["actions"][action])
    candidate["load_after"] = actual_load + (resource["backup_delta"] if action == "backup" else 0)
    child = {**plan, "plan_id": child_id, "public": {**plan["public"], "load": actual_load},
             "actions": {action: candidate}, "baseline": action,
             "parent_plan_id": parent_id, "observed_report": observed,
             "planning": {**chart, "selected": action, "resource_recheck_held": limit_reached}}
    runtime.db.execute("INSERT OR IGNORE INTO headlong_plan VALUES (?, ?, NULL, NULL)", (child_id, encode(child)))
    return child


def apply(runtime, plan_id, action, origin, *, crash=None, on_fault=None):
    if origin not in ("deterministic_rule", "chatgpt"):
        raise ValueError("unknown proposal origin")
    if not isinstance(action, str):
        raise ValueError("choice must be a structured action name")
    _table(runtime)
    row = runtime.db.execute("SELECT plan,action,result FROM headlong_plan WHERE plan_id=?", (plan_id,)).fetchone()
    if row is None:
        raise Denied("未知认知计划")
    if row["action"] is not None and row["action"] != action:
        raise Denied("该计划已绑定另一选择")
    proposal = json.loads(row["plan"])
    wire_version = version(proposal)
    if row["result"] is not None:
        receipt = json.loads(row["result"])
        version(receipt)
        return receipt
    candidate = proposal["actions"].get(action)
    chart = proposal.get("planning")
    if not candidate or (chart and action != chart["selected"]):
        raise Denied("选择超出当前合法候选或已确认的分支")
    dependencies = _revalidate(runtime, proposal)
    earlier = proposal.get("decision_state")
    if action != "rest":
        targets = {action: candidate["tool_revision"]}
        if action == "verify" and not chart:
            targets["backup"] = candidate["backup_revision"]
        for name, revision in targets.items():
            if {"op": "record", "object_ref": "work:" + name, "expected_rev": revision} not in runtime.candidates():
                raise Denied("模拟工作台目标已变")
    runtime.db.execute("UPDATE headlong_plan SET action=? WHERE plan_id=? AND action IS NULL", (action, plan_id))
    if action == "rest":
        receipt = {"observation": "no_workbench_change", "load_delta": 0, "action_id": None}
    else:
        revision = candidate["tool_revision"]
        receipt = _perform(runtime, action, revision, crash=crash, on_fault=on_fault)
        if action == "verify" and not chart and receipt["calendar_result"] == "confirmation_pending":
            backup_revision = candidate["backup_revision"]
            receipt["backup"] = _perform(runtime, "backup", backup_revision)
    actual_load = proposal["public"]["load"] + receipt["load_delta"] + receipt.get("backup", {}).get("load_delta", 0)
    result = {"contract_version": wire_version, "scope": SCOPE, "plan_id": plan_id, "action": action,
              "origin": origin, "dependencies": dependencies, "decision_state": earlier,
              "effect_cursor": runtime.cursor, "mechanisms": proposal.get("mechanisms", mechanisms.configuration()),
              "prediction": {"observation": candidate["predicts"], "load_after": candidate["load_after"]},
              "actual": {"observation": receipt["observation"], "load_after": actual_load}, "receipt": receipt,
              "match": candidate["predicts"] == receipt["observation"] and candidate["load_after"] == actual_load,
              "calendar_claim": "unknown" if proposal["public"]["calendar_source"] != "healthy" else "source_available"}
    if "shadow" in candidate:
        result["prediction"]["shadow"] = candidate["shadow"]
    if chart:
        result["planning"] = {"mode": chart["mode"], "covered": chart["covered"],
                              "report": proposal.get("observed_report"), "parent_plan_id": proposal.get("parent_plan_id"),
                              "resource_recheck_held": chart.get("resource_recheck_held", False)}
    if "attention" in proposal:
        result["attention"] = proposal["attention"]
    if "experience" in proposal:
        result["experience"] = proposal["experience"]
    record_result(runtime, proposal, result)
    return result
