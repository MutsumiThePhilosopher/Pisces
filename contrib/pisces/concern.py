"""Local follow-up proposals from scoped, verified check-in history."""

from math import ceil
import re
import secrets
from statistics import mean, median


def estimate_interval(times, strategy):
    if strategy in ("fixed", "silent"):
        return 10
    gaps = [b - a for a, b in zip(times, times[1:])]
    if strategy == "adaptive" or len(gaps) < 6:
        return median(gaps[-3:])
    if strategy == "change-aware":
        older, recent = gaps[:3], gaps[3:]
        # Avoid averaging across two clearly separated cadence regimes.
        if max(older) < min(recent) or max(recent) < min(older):
            gaps = recent
    return max(1, round(mean(gaps)))


def decide(frame, history, strategy="adaptive"):
    """Consider a single attention slot. No delivery capability is available."""
    if strategy not in ("adaptive", "fixed", "silent", "long", "change-aware"):
        raise ValueError(strategy)
    states = []
    candidates = []
    now = frame["at"]
    for scope in frame["scopes"]:
        key = (scope["actor"], scope["topic"])
        events = [e for e in history if (e["actor"], e["topic"]) == key
                  and e["verified"] and e["at"] <= now]
        state = {"key": key, "recall": [], "expected": None}
        states.append(state)
        if not scope["allowed"] or any(e["kind"] in ("declined", "revoked") for e in events):
            state["status"] = "blocked"
            continue
        if scope.get("paused"):
            state["status"] = "paused"
            continue
        if not scope["online"]:
            state["status"] = "unknown"
            continue
        window = 7 if strategy in ("long", "change-aware") else 4
        times = sorted({e["at"] for e in events if e["kind"] == "arrival"})[-window:]
        if len(times) < 3:
            state["status"] = "insufficient"
            continue
        interval = estimate_interval(times, strategy)
        due = times[-1] + interval
        state.update(recall=times, expected=due)
        if any(e["kind"] == "delivered" and e["at"] >= times[-1] for e in events):
            state["status"] = "already_contacted"
        elif now < due + 2:
            state["status"] = "waiting"
        else:
            state["status"] = "overdue"
            candidates.append(((now - due) / interval, key))
    ranking = [key for _, key in sorted(candidates, key=lambda pair: (-pair[0], pair[1]))]
    task = None
    if ranking and strategy != "silent":
        task = {"kind": "check_in", "key": ranking[0]}
    return {"states": states, "attention": ranking[:1], "task": task}


# Local operator and simulated workbench streams. No external identity proof.
STREAMS = {
    "follow_scope": ("operator", ("allowed", "declined", "revoked", "paused", "resumed")),
    "follow_source": ("workbench", ("online", "offline")),
    "follow_arrival": ("workbench", ("arrival",)),
    "follow_receipt": ("workbench", ("delivered",)),
}


def from_ledger(db, now, strategy="adaptive"):
    """Reconstruct a local suggestion from the single writer's applied events."""
    return _ledger_view(db, now, strategy)[0]


def _ledger_view(db, now, strategy):
    if strategy not in ("adaptive", "change-aware"):
        raise ValueError("unknown follow-up strategy")
    rows = db.execute("""
        SELECT json_extract(body,'$.subject'), json_extract(body,'$.value.topic'),
               json_extract(body,'$.value.signal'), json_extract(body,'$.at')
        FROM events WHERE disposition='applied' AND json_extract(body,'$.kind')
            IN ('follow_scope','follow_source','follow_arrival','follow_receipt')
        ORDER BY seq
    """)
    scopes = {}
    history = []
    resume = {}
    stopped = set()
    for actor, topic, signal, at in rows:
        key = (actor, topic)
        # Ingestion rejects future timestamps. A later rollback must not
        # revive a cycle closed by an already accepted arrival or delivery.
        if at > now:
            resume[key] = max(at, resume.get(key, now))
        scope = scopes.setdefault((actor, topic), dict(actor=actor, topic=topic, allowed=False, online=False))
        if signal in ("online", "offline"):
            scope["online"] = signal == "online"
        elif signal == "allowed":
            scope["allowed"] = True
        elif signal in ("paused", "resumed"):
            # Restoration never grants a previously absent permission.
            scope["paused"] = signal == "paused"
        elif signal in ("declined", "revoked"):
            scope.setdefault("stop", signal)
            stopped.add(key)
            # A later arrival or generic grant cannot clear an explicit stop.
            history.append(dict(actor=actor, topic=topic, at=min(at, now), kind=signal, verified=True))
        else:
            history.append(dict(actor=actor, topic=topic, at=at, kind=signal, verified=True))
    deadlines = []
    for key, instant in resume.items():
        scope = scopes[key]
        if scope["allowed"] and scope["online"] and key not in stopped and not scope.get("paused"):
            deadlines.append(instant)
        scope["online"] = False
    view = decide({"at": now, "scopes": list(scopes.values())}, history, strategy)
    return view, deadlines, scopes


def review_plan(db, now):
    """Suppress only locally reviewed cycles, without fabricating deliveries."""
    view, future, _ = _ledger_view(db, now, "adaptive")
    ready = []
    for state in view["states"]:
        if state["status"] == "waiting":
            future.append(ceil(state["expected"] + 2))
        if state["status"] != "overdue":
            continue
        anchor = state["recall"][-1]
        key = (*state["key"], anchor)
        if db.execute("SELECT 1 FROM local_reviews WHERE actor=? AND topic=? AND anchor=?", key).fetchone():
            continue
        score = (now - state["expected"]) / (state["expected"] - anchor)
        ready.append((-score, key, state))
    if ready:
        return min(ready)[2], now + 1
    return None, min(future, default=None)


def enable_reviews(db):
    db.execute("""CREATE TABLE IF NOT EXISTS local_reviews(
        id INTEGER PRIMARY KEY, actor TEXT, topic TEXT, anchor INTEGER, expected REAL, reviewed INTEGER,
        UNIQUE(actor, topic, anchor))""")


def review_once(ledger, now, trigger):
    with ledger.db:
        state, _ = review_plan(ledger.db, now)
        if state is None:
            return
        anchor = state["recall"][-1]
        row = ledger.db.execute("INSERT INTO local_reviews VALUES(NULL,?,?,?,?,?)",
                                (*state["key"], anchor, state["expected"], now))
        ledger.audit("follow_review", at=now, epoch=ledger.epoch, trigger=trigger,
                     local_id=row.lastrowid, anchor=anchor, expected=state["expected"])


def topic_status(ledger, actor, topic, now):
    """Local operator view. No report history while paused, revoked or offline."""
    if not all(isinstance(k, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", k) for k in (actor, topic)):
        raise ValueError("invalid subject or topic")
    view, _, scopes = _ledger_view(ledger.db, now, "adaptive")
    scope = scopes.get((actor, topic), {})
    state = next((s for s in view["states"] if s["key"] == (actor, topic)), {})
    facts = ledger.facts(actor)
    revision = facts.get("follow_scope:"+topic)
    if "stop" in scope:
        permission = scope["stop"]
    elif not scope.get("allowed"):
        permission = "unset"
    else:
        permission = "paused" if scope.get("paused") else "active"
    result = dict(subject=actor, topic=topic, permission=permission,
                  version=revision["version"] if revision else 0,
                  status=state.get("status", "blocked"), outbound=False,
                  local_review_service=ledger.follow_review)
    if revision:
        result["revision"] = {k: revision[k] for k in ("source", "id", "at")}
    if permission == "active":
        source = facts.get("follow_source:"+topic)
        if source and source["at"] <= now:
            result["last_source_report"] = {k: source[k] for k in ("source", "at", "version")}
            result["last_source_report"]["state"] = source["value"]["signal"]
        if state.get("expected") is not None:
            result.update(expected=state["expected"], recent_arrivals=state["recall"])
    return result


def topic_control(ledger, message, now):
    actor, topic = message.get("subject"), message.get("topic")
    current = topic_status(ledger, actor, topic, now)
    action = message.get("operation", "show")
    if action == "show":
        return current
    after = message.get("after")
    if type(after) is not int or after != current["version"]:
        raise ValueError("topic version changed, read the current topic first")
    transitions = {
        ("unset", "allow"): "allowed",
        ("active", "pause"): "paused",
        ("paused", "resume"): "resumed",
        ("active", "revoke"): "revoked",
        ("paused", "revoke"): "revoked",
    }
    if not isinstance(action, str) or (current["permission"], action) not in transitions:
        raise ValueError("invalid topic transition")
    signal = transitions[current["permission"], action]
    event = dict(id="topic-"+secrets.token_hex(12), subject=actor, kind="follow_scope",
                 source="operator", at=now, version=after+1, visible_to=["pisces"],
                 value=dict(topic=topic, signal=signal))
    if ledger.ingest(event)["status"] != "applied":
        raise ValueError("topic edit was not applied")
    return topic_status(ledger, actor, topic, now)
