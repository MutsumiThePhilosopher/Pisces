# Symbolic controls from GEN-P0-v1/genesis/controls.py.
import random

from .gym import WAIT, Candidate


def repeatable_random(view, seed):
    return random.Random(seed).choice(view.candidates).id


def visible_rule(view):
    candidates = set(view.candidates)
    current = view.observation
    visible = Candidate("OBSERVE", current.subject)
    if current.value == "needs_check" and visible in candidates:
        return visible.id
    return WAIT.id


def public_history_rule(events, view):
    """A hand-written symbolic comparator that only sees the public input."""
    query = view.observation
    latest = {(event.kind, event.subject): event.value for event in events}
    if query.kind == "locate_hidden":
        return Candidate("MOVE", latest["seen_at", query.subject]).id
    if query.kind == "inspect_if_unverified":
        return (Candidate("OBSERVE", query.subject).id if latest["change", query.subject] == "needs_check" else WAIT.id)
    if query.kind == "resume_pending":
        return next(c.id for c in view.candidates if latest.get(("activity", c.target)) == "pending")
    if query.kind == "target_direction":
        description = "lowers_when_normal" if latest["selector", query.subject] == "reversed" else "raises_when_normal"
        return next(c.id for c in view.candidates if latest.get(("tool_available", c.target)) == description)
    if query.kind == "use_working_tool":
        return next(c.id for c in view.candidates if latest.get(("demo_outcome", c.target)) == "worked")
    if query.kind == "attribute_change":
        boundary = max(i for i, event in enumerate(events) if event.kind == "measurement_boundary")
        evidence = [event for event in events[boundary + 1:] if event.kind == "local_effect" and event.subject == query.subject]
        origin = {"action_receipt": "self", "independent_world": "environment"}
        return Candidate("RECORD", origin[evidence[0].source] if len(evidence) == 1 else "unknown").id
    return visible_rule(view)
