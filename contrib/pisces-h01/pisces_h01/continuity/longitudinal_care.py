"""Deterministic temporal reduction of reviewed history and current native evidence."""
from dataclasses import dataclass

from .personal_state import DAY

HALF_LIFE = 30 * DAY
HORIZON = 120 * DAY
GAP_WINDOW = 2 * DAY
ANCHOR_FIELDS = frozenset(("biography", "preference", "activity", "commitment"))
ANCHOR_KINDS = frozenset(("impression", "observed", "self_report"))
MIN_STRENGTH = .18


@dataclass(frozen=True)
class LongConcern:
    topic: str
    strength: float
    priority: float
    state: str
    support: tuple
    current_ref: str | None
    changed_at: int | None
    review_until: int | None


def _supports(claims, now):
    newest = {}
    for row in claims:
        if (row.field in ANCHOR_FIELDS and row.kind in ANCHOR_KINDS and row.confidence >= .5
                and 0 <= now - row.occurred < HORIZON
                and (row.valid_until is None or now < row.valid_until)):
            previous = newest.get(row.origin)
            # Re-reading or copying one event keeps its original age.
            if previous is None or (row.occurred, row.confidence) < (previous.occurred, previous.confidence):
                newest[row.origin] = row
    # One anchor per UTC day, so repeated logs on the same day cannot inflate a concern.
    days = {}
    for row in newest.values():
        day = row.occurred // DAY
        prior = days.get(day)
        if prior is None or (row.confidence, row.origin) > (prior.confidence, prior.origin):
            days[day] = row
    return tuple(days[d] for d in sorted(days)[-8:])


def _phase(claims, latest):
    phases = [(r.occurred, r.available_at, r.value) for r in claims
              if r.field == "phase" and r.kind in ("observed", "self_report")
              and r.confidence == 1 and r.value in ("declined", "resolved", "reopened")]
    if latest and latest.confidence == 1 and latest.value in ("declined", "resolved", "reopened"):
        phases.append((latest.occurred, latest.observed, latest.value))
    if not phases:
        return None, None
    # At the same occurrence and review instant, a withdrawal/refusal beats reopening.
    when, _, value = max(phases, key=lambda p: (p[0], p[1], p[2] != "reopened", p[2]))
    return when, value


def derive(archive, live, now, held=()):
    """A history-supported disposition can persist without issuing a request."""
    groups = {}
    for item in archive:
        groups.setdefault(item.topic, []).append(item)
    result = {}
    for topic, records in groups.items():
        anchors = _supports(records, now)
        if len(anchors) < 2:
            continue
        strength = min(1., sum(a.confidence * 2 ** (-(now - a.occurred) / HALF_LIFE)
                              for a in anchors) / 3)
        phase_at, phase = _phase(records, live.get(topic + "/phase"))
        need = live.get(topic + "/need")
        state, priority, end, ref, change_at = "long_term", 0., None, None, None
        if topic in held:
            state = "held"
        elif phase in ("declined", "resolved"):
            state = "paused" if phase == "declined" else "resolved"
        elif strength < MIN_STRENGTH:
            state = "faded"
        elif (need and need.category in ("current", "unknown") and need.confidence == 1
              and 0 <= now - need.occurred < GAP_WINDOW
              and (phase_at is None or need.occurred >= phase_at)
              and (need.valid_until is None or now < need.valid_until)):
            end = min(need.occurred + GAP_WINDOW, need.valid_until or 2**53)
            priority = strength * (end - now) / (end - need.occurred)
            ref, change_at = need.ref, need.occurred
            if priority >= MIN_STRENGTH:
                state = "active"
        result[topic] = LongConcern(topic, round(strength, 6), round(priority, 6), state,
                                   tuple((a.source, a.handle, a.revision) for a in anchors),
                                   ref, change_at, end)
    return result
