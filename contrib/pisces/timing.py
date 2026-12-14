"""Discrete arrival forecasts from observable calendar windows."""

from bisect import bisect_left, bisect_right
from collections import Counter

COVERED = ("coverage", "received")
TIMING_MODES = ("fixed", "hazard", "change-point", *COVERED)
REVIEW_OFFSETS = (0, 15, 45)
HISTORY = 8
MIN_WINDOWS = 4
MISSING = len(REVIEW_OFFSETS)
ABSENCE_THRESHOLD = .65


def arrival_window(target, history, now):
    """Project the contiguous, locally timed suffix into the observation clock."""
    events, current = [], None
    for event, stamp in history:
        if stamp is None or stamp > now:
            # Old journals have no trustworthy acquisition times. Re-establish
            # health and registration after this point before learning silence.
            events, current = [], None
            continue
        # Never activate future-dated material early. A late outage report can
        # exclude earlier silence, but delayed recovery cannot make it reliable.
        at = max(event["at"], stamp)
        if event["kind"] == "health" and not event["value"]["healthy"]:
            at = min(event["at"], stamp)
        projected = dict(event, at=at)
        events.append(projected)
        if event["id"] == target["id"]:
            current = projected
    return current, events


def observable(health, start, end):
    current = None
    for event in health:
        at = event["at"]
        if at > end:
            break
        if at > start and current is not True:
            return False
        current = event["value"]["healthy"]
    return current is True


def segment(buckets):
    """Ordered categorical evidence under a symmetric Dirichlet(1/2) prior."""
    counts = [.5] * (MISSING + 1)
    likelihood = 1.
    for bucket in buckets:
        likelihood *= counts[bucket] / sum(counts)
        counts[bucket] += 1
    return likelihood, [value / sum(counts) for value in counts]


def change_forecast(buckets, first_remaining):
    """Average no change and one unknown split, conditioned on current silence."""
    absent, missing, shifted = 0., 0., 0.
    for cut in range(len(buckets)):
        prior = .5 if cut == 0 else .5 / (len(buckets) - 1)
        prefix, _ = segment(buckets[:cut])
        suffix, distribution = segment(buckets[cut:])
        weight = prior * prefix * suffix
        mass = weight * sum(distribution[first_remaining:])
        absent += mass
        missing += weight * distribution[MISSING]
        if cut:
            shifted += mass
    return missing / absent, shifted / absent


def interrupted(gaps, start, end):
    # Integer timestamps cannot order activity within a restart second.
    for gap in gaps:
        last, resumed = gap["last_record"], gap["resumed_at"]
        if last is None:
            if start <= resumed:
                return True
        elif start <= max(last, resumed) and end >= min(last, resumed):
            return True
    return False


def time_forecast(target, events, now, *, change_point=False, gaps=(), coverage=False):
    """Condition on no visible arrival through this time; censor unavailable sources."""
    due = target["value"]["due"]
    elapsed = now - due
    if elapsed < 0 or (coverage and target["at"] > now):
        return {"state": "future", "p_missing": None, "support": [], "censored": 0}
    if coverage and target["at"] > due:
        return {"state": "unknown", "reason": "late_registration", "p_missing": None,
                "support": [], "censored": 0}
    events = sorted(events, key=lambda event: event["at"])
    health = [event for event in events if event["kind"] == "health"]
    if interrupted(gaps, min(target["at"], due), now):
        return {"state": "unknown", "reason": "controller_gap", "p_missing": None, "support": [], "censored": 0}
    if not observable(health, min(target["at"], due), now):
        return {"state": "unknown", "p_missing": None, "support": [], "censored": 0}
    arrivals = {event["value"]["expected_version"]: event["at"] for event in reversed(events)
                if event["kind"] == "confirmation"}
    previous = [event for event in events if event["kind"] == "expectation" and event["version"] < target["version"]]
    previous = sorted(previous, key=lambda event: event["version"])[-HISTORY:]
    support, censored = [], 0
    for episode, subsequent in zip(previous, previous[1:] + [target]):
        boundary = episode["value"]["due"]
        horizon = boundary + REVIEW_OFFSETS[-1]
        arrival = arrivals.get(episode["version"], horizon + 1)
        end = min(arrival, horizon)
        if ((coverage and episode["at"] > boundary) or end > now or subsequent["at"] <= end or end < episode["at"]
                or interrupted(gaps, min(episode["at"], boundary), end)
                or not observable(health, episode["at"], end)):
            censored += 1
            continue
        support.append({"event": episode["id"], "bucket": bisect_left(REVIEW_OFFSETS, arrival - boundary)})
    if len(support) < MIN_WINDOWS:
        return {"state": "insufficient_history", "p_missing": None, "support": support, "censored": censored}
    first_remaining = bisect_right(REVIEW_OFFSETS, elapsed)
    if change_point:
        probability, shift = change_forecast([item["bucket"] for item in support], first_remaining)
        return {"state": "observed_absence", "p_missing": probability, "p_change": shift,
                "support": support, "censored": censored}
    remaining = range(first_remaining, MISSING + 1)
    counts = Counter(item["bucket"] for item in support)
    total = sum(counts[cell] + .5 for cell in remaining)
    probability = (counts[MISSING] + .5) / total
    return {"state": "observed_absence", "p_missing": probability, "support": support, "censored": censored}


def defer_for_timing(timing):
    probability = timing.get("p_missing") if timing else None
    return probability is not None and probability < ABSENCE_THRESHOLD
