"""A bounded simulated workspace with independently removable broadcasts."""

from prediction import action_costs
from timing import defer_for_timing

ATTENTION_MODES = ("fixed", "competition", "paced", "no-journal", "no-load", "idle-recall", "idle-memory", "paced-memory", "self-cpu", "reaped-cpu", "forecast-cpu", "warm-cpu")
CPU_FORECAST_MODES = ("forecast-cpu", "warm-cpu")
CPU_BUDGET_NS = 25_000_000
EPISODE_MODES = ("idle-memory", "paced-memory")
PACED_MODES = ("paced", "paced-memory")
RESOURCE_MAX_AGE = 120
RECALL_WINDOW = 300
IDLE_RECALL_INTERVAL = 20
WORKSPACE_SLOTS = 2
EFFORT_SECONDS = 60
EFFORT_BUDGET = 3


def bid(source, action, priority, refs=()):
    return {"source": source, "action": action, "priority": round(priority, 4), "refs": list(refs)}


def rank(snapshot, mode, measurement, repeats, memory=None):
    """Broadcast at most two bids, then let the deliberation consume the winner."""
    options = snapshot["options"]
    load = measurement["cpu_busy_pct"] / 100 if measurement and mode != "no-load" else None
    regulation_priority = .24 + .72 * load if load is not None else .32
    regulation_refs = [measurement["id"]] if load is not None else []
    bids = [bid("regulation", "rest", regulation_priority, regulation_refs)]
    if "research" in options:
        bids.append(bid("inquiry", "research", .42 - .25 * (load or 0)))

    def calendar_refs(action):
        # Match the grant scope retained by Ledger.propose and checked at settlement.
        return [fact["id"] for key, fact in snapshot["dependencies"].items()
                if not key.startswith("grant:") or key == f"grant:{action}"]

    if "continue" in options:
        bids.append(bid("commitment", "continue", .86, calendar_refs("continue")))
    if "check" in options:
        costs = action_costs(snapshot["forecasts"]) if snapshot["policy"] == "value" else {}
        priority = .64
        if (costs and costs["rest"] < costs["check"]) or defer_for_timing(snapshot.get("timing")):
            priority = .28
        overdue = max(0, snapshot["now"] - snapshot["target"]["value"]["due"])
        bids.append(bid("prediction", "check", priority + min(.10, overdue / 600), calendar_refs("check")))

    inquiry = snapshot.get("inquiry")
    if inquiry:
        # A small retrospective gain can lose to a fresh journal pair.
        # Settle outstanding experiments even when their gain was negative.
        gain = inquiry.get("original_errors", 0) - inquiry.get("trial_errors", 0)
        priority = .42 + .05 * gain if inquiry["state"] == "waiting" else .66
        bids.append(bid("inquiry", "explore", priority - .25 * (load or 0), inquiry["refs"]))

    if memory and mode in EPISODE_MODES:
        linked = len(memory["refs"]) > 1 or "review" in memory or "follow" in memory
        priority = .46 + .04*linked + .10*("review" in memory or "follow" in memory)
        bids.append(bid("episode", "associate" if linked else "reflect",
                        priority - .32*(load or 0), memory["refs"]))

    notes = snapshot["notes"]
    if notes and mode != "no-journal":
        action = "associate" if len(notes) > 1 else "reflect"
        priority = .52 + (.06 if action == "associate" else 0)
        priority -= .24 * min(repeats, 2) + .32 * (load or 0)
        bids.append(bid("journal", action, priority, [note["id"] for note in notes]))

    if mode in CPU_FORECAST_MODES:
        for item in bids:
            if item["source"] in ("journal", "inquiry"):
                forecast = snapshot["forecasts"][item["action"]].get("cpu_forecast")
                if forecast:
                    # Limit discretionary work to a tenth of a 250 ms sampling window.
                    item["expected_cpu_ns"] = forecast["median_ns"]
                    if forecast["median_ns"] > CPU_BUDGET_NS:
                        item["priority"] = round(item["priority"] * .25, 4)

    if mode in PACED_MODES:
        # External deadlines keep their original bids. This is a soft cost,
        # independent of CPU and memory admission checks.
        for item in bids:
            if item["source"] in ("journal", "inquiry", "episode"):
                expected = snapshot["forecasts"][item["action"]]["internal_units"]
                item["projected_units"] = snapshot["recent_units"] + expected
                if item["projected_units"] > EFFORT_BUDGET:
                    item["priority"] = round(item["priority"] * .25, 4)

    ranked = sorted(bids, key=lambda item: -item["priority"])
    return {"mode": mode, "bids": ranked, "broadcast": ranked[:WORKSPACE_SLOTS],
            "measurement": measurement if mode != "no-load" else None, "repeat_recalls": repeats if mode != "no-journal" else 0}


def next_idle_review(snapshot, recent_recalls):
    workspace = snapshot["workspace"]
    if not any(item["source"] == "journal" for item in workspace["bids"]):
        return None, "no_journal_bid"
    if workspace["broadcast"][0]["source"] == "journal":
        return snapshot["now"] + IDLE_RECALL_INTERVAL, "journal_followup"

    expiration_times = [at + RECALL_WINDOW + 1 for at in recent_recalls]
    measurement = workspace["measurement"]
    measurement_expiry = measurement["at"] + RESOURCE_MAX_AGE + 1 if measurement else None
    boundaries = set(expiration_times)
    if measurement_expiry is not None:
        boundaries.add(measurement_expiry)
    for instant in sorted(boundaries):
        repeats = sum(expiry > instant for expiry in expiration_times)
        reading = measurement if measurement_expiry is not None and instant < measurement_expiry else None
        workspace_at_review = rank(snapshot | {"now": instant}, workspace["mode"], reading, repeats)
        if workspace_at_review["broadcast"][0]["source"] == "journal":
            return instant, "journal_bid_reopens"
    return None, "journal_bid_held"


def decision_view(snapshot):
    """Give the workspace consumer only the winning slots, without provenance IDs."""
    workspace = snapshot.get("workspace")
    if workspace is None:
        return snapshot
    slots = [{field: item[field] for field in ("source", "action", "priority")}
             for item in workspace["broadcast"][:WORKSPACE_SLOTS]]
    view = {"broadcast": slots}
    if workspace["mode"] in ("self-cpu", "reaped-cpu", *CPU_FORECAST_MODES) and any(s["source"] == "regulation" for s in slots):
        view["measurement"] = workspace["measurement"]
    return {"workspace": view}


def changed_winner(previous, current):
    """A new measurement alone need not interrupt a still-valid choice."""
    old, new = (workspace["broadcast"][0] for workspace in (previous, current))
    if (old["source"], old["action"]) != (new["source"], new["action"]):
        return True
    return old["source"] != "regulation" and old["refs"] != new["refs"]
