"""Replaceable, side-effect-free Headlong mechanisms and their rule controls."""

from .headlong_contract import Prediction
from .headlong_forecast import estimate

RULE = "rule"
MECHANISMS = {
    "prediction": frozenset((RULE, "reserve_load", "receipt_calibrated")),
    "attention": frozenset((RULE, "load_first", "receipt_competition")),
    "experience": frozenset((RULE, "without_memo", "feedback_frozen", "feedback")),
    "planning": frozenset((RULE, "direct_only", "short_branch")),
}
OUTCOMES = {
    "continue": ("agenda_prepared", 1),
    "verify": ("calendar_checked", 3),
    "backup": ("backup_draft_prepared", 1),
    "review": ("memory_reopened", 1),
    "associate": ("association_recorded", 1),
    "rest": ("no_workbench_change", 0),
}


def configuration(overrides=None):
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict) or set(overrides) - set(MECHANISMS):
        raise ValueError("unknown Headlong mechanism slot")
    result = {slot: overrides.get(slot, RULE) for slot in MECHANISMS}
    for slot, name in result.items():
        if not isinstance(name, str) or name not in MECHANISMS[slot]:
            raise ValueError(f"unknown {slot} mechanism: {name!r}")
    return result


def project(public, experience):
    return {**public, "memo": None} if experience == "without_memo" else dict(public)


def eligible(public):
    options = {"rest": 50 if public["load"] >= 5 else 0}
    if public["meeting"] and public["calendar_source"] == "healthy":
        if public["overdue"]:
            options["verify"] = 30
        elif public["meeting"]["status"] == "pending":
            options["continue"] = 20
    if public["memo"] and (not public["meeting"] or public["calendar_source"] == "healthy"):
        options["review"] = 10
        if not public["meeting"]:
            options["associate"] = 5
    return options


def predict(public, action, mechanism, history=()):
    observation, effort = OUTCOMES[action]
    reserve = int(mechanism == "reserve_load" and action == "verify")
    feedback = estimate(history, action=action) if mechanism == "receipt_calibrated" else None
    if feedback is not None and feedback["mean_load_delta"] is not None:
        effort = feedback["mean_load_delta"]
    return Prediction(observation, public["load"] + effort + reserve, feedback)


def attend(options, predictions, broadcast, mechanism):
    scores = dict(options)
    if broadcast == "recent_memory" and "review" in scores:
        scores["review"] += 25
    if mechanism == "load_first":
        return {action: -predictions[action].load_after for action in scores}
    return scores
