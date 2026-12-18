"""Precommitment, observation windows and append-only adjudications. No active probes here."""
from __future__ import annotations

from collections import defaultdict
import json
import math

from . import issues, probes, world
from .codec import (Rejected, array, canonical, fields, hashed, name, number, one, require,
                    text, timestamp, uid, unique_ids)
from .events import effect
from .store import rows, stage, value

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id TEXT PRIMARY KEY, seq INTEGER, created INTEGER, branch TEXT, matcher TEXT, object TEXT,
  target TEXT, conditions TEXT, basis TEXT, outcomes TEXT, probabilities TEXT,
  start INTEGER, deadline INTEGER, coverage TEXT, grace INTEGER, epsilon REAL,
  digest TEXT, owner TEXT);
CREATE INDEX IF NOT EXISTS prediction_due ON predictions(deadline);
CREATE INDEX IF NOT EXISTS prediction_target ON predictions(matcher,object,branch,deadline);
CREATE TABLE IF NOT EXISTS decisions (
  prediction TEXT PRIMARY KEY, status TEXT, last_ref TEXT, sample_at INTEGER);
CREATE INDEX IF NOT EXISTS decisions_by_status ON decisions(status);
CREATE TABLE IF NOT EXISTS outcomes (
  id TEXT PRIMARY KEY, prediction TEXT, status TEXT, actual TEXT, evidence TEXT,
  conditions TEXT, brier REAL, surprise REAL, received INTEGER, seq INTEGER,
  reason TEXT, previous TEXT, sample_at INTEGER);
CREATE INDEX IF NOT EXISTS choices_by_prediction ON outcomes(prediction,seq);
CREATE TABLE IF NOT EXISTS excluded (
  prediction TEXT, observation TEXT, reason TEXT, PRIMARY KEY(prediction,observation));
"""

FINAL = ("verified", "contradicted")
STATES = (*FINAL, "pending", "expired_unobserved", "inapplicable", "invalid",
          "cancelled", "qualitative")
MAX_MS = 31 * 86400 * 1000


def validate(op, p):
    if op == "cancel":
        fields(p, ["prediction", "reason"])
        uid(p["prediction"])
        text(p["reason"], 320)
        return
    fields(p, ["target"], ["outcomes", "probabilities", "condition_refs", "belief_refs",
                           "horizon_ms", "horizon", "coverage_required"])
    t = p["target"]
    matcher = probes.target(t)
    unique_ids(p.get("condition_refs", []), 8)
    unique_ids(p.get("belief_refs", []), 8)
    if matcher == "qualitative":
        fields(p, ["target"], ["belief_refs"])
        return
    require(("horizon_ms" in p) != ("horizon" in p), "horizon")
    if "horizon" in p:
        window = fields(p["horizon"], ["start", "deadline"])
        require(0 < timestamp(window["deadline"]) - timestamp(window["start"]) <= MAX_MS, "window")
    else:
        number(p["horizon_ms"], 2, MAX_MS, integer=True)
    expected = probes.COVERAGE[matcher]
    require(p.get("coverage_required", expected) == expected, "coverage")
    outcomes = [name(x, 64) for x in array(p.get("outcomes"), 16, 2)]
    require(len(set(outcomes)) == len(outcomes), "duplicate_outcome")
    if matcher != "event/v1" or "value" in t:
        require(outcomes == ["yes", "no"], "binary_outcomes")
    probs = [number(x, 0, 1) for x in array(p.get("probabilities"), 16, 2)]
    require(len(probs) == len(outcomes) and abs(math.fsum(probs) - 1) < 1e-9, "probabilities")


def _basis(db, aid):
    b = db.execute("SELECT a.since,a.until,a.scope,b.* FROM atoms a JOIN beliefs b ON a.id=b.atom "
                   "WHERE a.id=?", (aid,)).fetchone()
    require(b and not b["scope"].startswith(("child:", "simulation:")), "unknown_basis")
    return dict(atom=aid, revision=b["revision_ref"], status=b["status"],
                incomplete=bool(b["incomplete"]), since=b["since"], until=b["until"])


def bind(store, op, p, now, owner="model"):
    """Lock probabilities and relative horizons to runtime acceptance, never request creation."""
    db = store.db
    if op == "cancel":
        pred = db.execute("""
            SELECT p.owner,p.deadline,d.status FROM predictions p JOIN decisions d ON d.prediction=p.id
            WHERE p.id=?""", (p["prediction"],)).fetchone()
        require(pred and pred["status"] in ("pending", "qualitative") and
                (pred["deadline"] is None or now < pred["deadline"]) and
                (owner == "operator" or owner == pred["owner"]), "not_cancellable")
        return p, [p["prediction"]]
    cfg, t = store.control.cfg, p["target"]
    refs, conditions = [], []
    for ref in p.get("condition_refs", []):
        if value(db, "SELECT 1 FROM atoms WHERE id=?", (ref,)):
            cond = _basis(db, ref)
            refs.append(cond["revision"])
        else:
            row = store.ref(ref)
            require(row["branch"] == store.control.root and row["kind"] == "action",
                    "condition_type")
            # This means the action step exists. It says nothing about its external success.
            cond = dict(action=ref)
            refs.append(ref)
        conditions.append(cond)
    basis = [_basis(db, aid) for aid in p.get("belief_refs", [])]
    refs.extend(b["revision"] for b in basis)
    locked = dict(target=t, conditions=conditions, basis=basis, grace=cfg["prediction_late_grace_seconds"]
                  * 1000, epsilon=cfg["epsilon"], coverage_required=probes.COVERAGE[t["matcher"]])
    if t["matcher"] == "qualitative":
        return locked, refs
    if "horizon" in p:
        start, deadline = p["horizon"]["start"], p["horizon"]["deadline"]
    else:
        start, deadline = now + 1, now + p["horizon_ms"]
    require(now < start < deadline <= now + MAX_MS and deadline + locked["grace"] < world.END,
            "not_prospective")
    if "instance" in t:
        require(not value(db, "SELECT 1 FROM observed_instances WHERE instance=?", (t["instance"],)),
                "result_already_observed")
    locked.update(start=start, deadline=deadline, outcomes=p["outcomes"],
                  probabilities=p["probabilities"])
    return locked, refs


def register(db, event, seq):
    p, pid = event["payload"], event["event_id"]
    t, matcher = p["target"], p["target"]["matcher"]
    db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (pid, seq, event["observed_at"], event["branch_id"], matcher, t.get("object"),
                canonical(t), canonical(p["conditions"]), canonical(p["basis"]),
                canonical(p.get("outcomes", [])), canonical(p.get("probabilities", [])),
                p.get("start"), p.get("deadline"), p["coverage_required"], p["grace"],
                p["epsilon"], hashed(p), event["producer"]))
    db.execute("INSERT INTO decisions VALUES(?,?,NULL,NULL)",
               (pid, "qualitative" if matcher == "qualitative" else "pending"))


def _applicable(db, p, at, seq):
    checks, refs = [], []
    for cond in json.loads(p["conditions"]):
        if "action" in cond:
            checks.append(dict(action=cond["action"], state="supported"))
            refs.append(cond["action"])
            continue
        r = db.execute("""
            SELECT current,revision_ref FROM revisions WHERE atom=? AND ts<=? AND seq<?
            ORDER BY seq DESC,rowid DESC LIMIT 1""", (cond["atom"], at, seq)).fetchone()
        if r:
            info = json.loads(r["current"])
            state = "unknown" if info["incomplete"] else info["status"]
            refs.append(r["revision_ref"])
        else:
            state = "unknown"
        if not cond["since"] <= at < cond["until"]:
            state = "outside_interval"
        checks.append(dict(atom=cond["atom"], state=state, revision=r["revision_ref"] if r else None))
    states = {c["state"] for c in checks}
    status = "false" if states & {"refuted", "outside_interval"} else (
        "unknown" if states - {"supported"} else "true")
    return status, checks, refs


def score(labels, probs, actual, epsilon):
    i = labels.index(actual)
    best = max(probs)
    verdict = "verified" if probs[i] == best and probs.count(best) == 1 else "contradicted"
    if len(labels) == 2:
        brier = (probs[0] - int(i == 0))**2
    else:
        brier = math.fsum((x - int(i == j))**2 for j, x in enumerate(probs))
    return verdict, round(brier, 12), round(-math.log(max(epsilon, probs[i])), 12)


def _decide(db, event, seq, p, status, reason, *, evidence=(), sample_at=None,
            actual=None, conditions=(), condition_refs=()):
    pid, previous = p["id"], p["last_ref"]
    brier, surprise = None, None
    if actual is not None:
        status, brier, surprise = score(json.loads(p["outcomes"]), json.loads(p["probabilities"]),
                                        actual, p["epsilon"])
    if previous:
        old = db.execute("SELECT * FROM outcomes WHERE id=?", (previous,)).fetchone()
        if (old["status"], old["actual"], old["reason"], old["evidence"]) == (
                status, actual, reason, canonical(list(evidence))):
            return
    basis = json.loads(p["basis"])
    refs = [pid, *evidence, *condition_refs, *(b["revision"] for b in basis)]
    if previous:
        refs.append(previous)
    record = dict(prediction=pid, status=status, actual=actual, reason=reason, sample_at=sample_at,
                  brier=brier, surprise=surprise, conditions=list(conditions), basis=basis,
                  evidence=list(evidence), previous=previous, commitment=p["digest"])
    spec = effect(event, "prediction.resolved", record, refs)
    stage(db, spec)
    eid = spec["eid"]
    db.execute("INSERT INTO outcomes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (eid, pid, status, actual, canonical(list(evidence)), canonical(list(conditions)),
                brier, surprise, event["observed_at"], seq, reason, previous, sample_at))
    db.execute("UPDATE decisions SET status=?,last_ref=?,sample_at=? WHERE prediction=?",
               (status, eid, sample_at, pid))
    links = [eid, *refs]
    # Errors and blind spots are separate. A missing measurement carries no surprise.
    for kind, active in (("prediction_error", status == "contradicted" or
                          brier is not None and brier >= .25),
                         ("coverage_gap", status == "expired_unobserved")):
        issues.change(db, event, kind, pid, links, dict(record, target=json.loads(p["target"])),
                      opened=active)


def cancel(db, event, seq):
    data = event["payload"]
    p = db.execute("SELECT p.*,d.* FROM predictions p JOIN decisions d ON p.id=d.prediction "
                   "WHERE p.id=?", (data["prediction"],)).fetchone()
    _decide(db, event, seq, p, "cancelled", data["reason"])


def _exclude(db, p, obs, why):
    db.execute("INSERT OR IGNORE INTO excluded VALUES(?,?,?)", (p["id"], obs["id"], why))


def _event_result(p, target, detail):
    if detail.get("topic") != target["topic"]:
        return None
    if "instance" in target and detail.get("instance") != target["instance"]:
        return None
    if "value" in target:
        if target["value"] == detail["value"]:
            return "yes"
        # A known, unique outcome cannot recur. An unrelated occurrence
        # in a repeating stream cannot establish absence over the whole window.
        return "no" if "instance" in target else None
    if detail["value"] == "absent":
        return None
    return detail["value"]


def _covered(intervals, start, end):
    """Integer millisecond inclusive windows. Only contiguous, explicit coverage counts."""
    refs = []
    for lo, hi, sid in sorted(intervals):
        if lo > start:
            break
        if hi >= start:
            refs.append(sid)
            start = hi + 1
        if start > end:
            return refs if len(refs) <= 64 else []
    return []


def _settle(db, event, seq, p):
    now, pid = event["observed_at"], p["id"]
    t = json.loads(p["target"])
    deadline = p["deadline"]
    intervals = []
    labels = json.loads(p["outcomes"])
    candidates = db.execute("""
        SELECT * FROM observations WHERE matcher=? AND object=? AND branch=? AND seq>?
        AND observed<=? AND covered AND occurred>=?
        AND (occurred<=? OR json_extract(detail,'$.interval_start')<=?)
        ORDER BY occurred,seq,id""",
        (p["matcher"], p["object"], p["branch"], p["seq"], deadline + p["grace"],
         p["start"], deadline, deadline))
    for obs in candidates:
        detail = json.loads(obs["detail"])
        at = obs["occurred"]
        if p["matcher"] == "event/v1" and "interval_start" in detail:
            if detail["topic"] == t["topic"]:
                intervals.append((detail["interval_start"], at, obs["id"]))
            continue
        if p["matcher"] == "event/v1":
            actual = _event_result(p, t, detail)
        else:
            actual = probes.classify(t, detail)
        if actual is None:
            continue
        cond, checks, links = _applicable(db, p, at, obs["seq"])
        if cond != "true":
            _exclude(db, p, obs, "condition_" + cond)
            continue
        if actual not in labels:
            return _decide(db, event, seq, p, "invalid", "outcome_not_enumerated",
                           evidence=[obs["id"]], conditions=checks, condition_refs=links, sample_at=at)
        return _decide(db, event, seq, p, None, "observed", actual=actual, evidence=[obs["id"]],
                       sample_at=at, conditions=checks, condition_refs=links)
    if now < deadline:
        return
    condition, checks, links = _applicable(db, p, deadline, seq)
    args = dict(conditions=checks, condition_refs=links, sample_at=deadline)
    if condition == "false":
        return _decide(db, event, seq, p, "inapplicable", "condition_false", **args)
    absence = ("no" if "value" in t else "absent")
    cover = _covered(intervals, p["start"], deadline)
    if condition == "true" and cover and absence in labels:
        # A partial condition interval is not enough to assert a negative.
        for c in json.loads(p["conditions"]):
            if "atom" in c and (c["since"] > p["start"] or c["until"] <= deadline or
                    c["status"] != "supported" or c["incomplete"] or value(db, """
                    SELECT 1 FROM revisions WHERE atom=? AND seq>? AND ts<=?""",
                    (c["atom"], p["seq"], deadline))):
                cover = []
                break
        if cover:
            return _decide(db, event, seq, p, None, "confirmed_absence", evidence=cover,
                           actual=absence, **args)
    reason = "condition_unknown" if condition == "unknown" else "insufficient_coverage"
    _decide(db, event, seq, p, "expired_unobserved", reason, **args)


def observe(db, event, seq):
    """Late evidence can replace an adjudication but never overwrite an old result."""
    data = event["payload"]
    sql = """SELECT p.*,d.* FROM predictions p JOIN decisions d ON p.id=d.prediction
             WHERE p.branch=? AND d.status NOT IN ('cancelled','invalid','qualitative')"""
    params = [event["branch_id"]]
    now = event["observed_at"]
    if event["kind"] == "h01.clock.advanced":
        sql += " AND d.status='pending' AND p.deadline<=?"
        params.append(now)
    else:
        # A fresh reading is irrelevant to a long-settled window. For
        # coverage use its *start*, since a fragment can straddle the deadline.
        earliest = data["detail"].get("interval_start", event["occurred_at"])
        sql += """ AND p.matcher=? AND p.object=? AND p.deadline>=?"""
        params.extend([data["matcher"], data["object"], earliest])
        # Also close due pending windows, without manufacturing an exclusion
        # for every later, unrelated observation.
        sql += """ UNION ALL SELECT p.*,d.* FROM decisions d JOIN predictions p ON p.id=d.prediction
                   WHERE d.status='pending' AND p.branch=? AND p.matcher=? AND p.object=?
                   AND p.deadline<?"""
        params.extend([event["branch_id"], data["matcher"], data["object"], earliest])
    for p in rows(db, sql + " ORDER BY p.seq", params):
        if data.get("matcher") and p["deadline"] < earliest:
            _settle(db, event, seq, p)
            continue
        if data.get("matcher") == "event/v1":
            detail, target = data["detail"], json.loads(p["target"])
            if detail["topic"] != target["topic"]:
                continue
            if "instance" in target and "interval_start" not in detail:
                if target["instance"] != detail.get("instance"):
                    continue
                if event["occurred_at"] <= p["created"]:
                    # Invalidate even a previously scored absence. The grace
                    # boundary must never legitimize a post-hoc commitment.
                    _decide(db, event, seq, p, "invalid", "event_predates_registration",
                            evidence=[event["event_id"]], sample_at=event["occurred_at"])
                    continue
        if data.get("matcher") and event["occurred_at"] < p["start"]:
            _exclude(db, p, {"id": event["event_id"]}, "outside_window")
            continue
        if now > p["deadline"] + p["grace"] and data.get("matcher"):
            _exclude(db, p, {"id": event["event_id"]}, "after_grace")
            if p["status"] != "pending":
                continue
        _settle(db, event, seq, p)


def due(db, now):
    return value(db, """SELECT 1 FROM decisions d JOIN predictions p ON p.id=d.prediction
                         WHERE d.status='pending' AND p.deadline<=? LIMIT 1""", (now,))


def report(db, state=None):
    if state:
        one(state, STATES, "prediction_state")
    predictions = []
    by_group = defaultdict(list)
    counts = dict.fromkeys(STATES, 0)
    for p in rows(db, """SELECT p.*,d.status,d.last_ref FROM predictions p
                         JOIN decisions d ON d.prediction=p.id ORDER BY p.seq"""):
        for key in ("target", "conditions", "basis", "outcomes", "probabilities"):
            p[key] = json.loads(p[key])
        counts[p["status"]] += 1
        results = rows(db, "SELECT * FROM outcomes WHERE prediction=? ORDER BY seq,rowid", (p["id"],))
        for r in results:
            r["conditions"], r["evidence"] = json.loads(r["conditions"]), json.loads(r["evidence"])
        p["history"] = results
        p["excluded"] = rows(db, "SELECT observation,reason FROM excluded WHERE prediction=? "
                             "ORDER BY observation", (p["id"],))
        if p["status"] in (*FINAL, "expired_unobserved"):
            group = p["matcher"] + ("/binary" if len(p["outcomes"]) == 2 else "/multiclass")
            by_group[group].append(p)
        if not state or state == p["status"]:
            predictions.append(p)
    metrics = {}
    for group, items in by_group.items():
        scored = [p for p in items if p["status"] in FINAL]
        n = len(scored)
        bins = defaultdict(list)
        for p in scored:
            for label, prob in zip(p["outcomes"], p["probabilities"]):
                bins[label, min(9, int(prob * 10))].append((prob, int(p["history"][-1]["actual"] == label)))
        calibration = [dict(label=label, decile=i, n=len(samples),
                            mean_p=math.fsum(x for x, _ in samples) / len(samples),
                            observed=math.fsum(y for _, y in samples) / len(samples))
                       for (label, i), samples in sorted(bins.items())]
        metrics[group] = dict(n=n, eligible=len(items), coverage=n / len(items), calibration=calibration,
                              **{k: math.fsum(p["history"][-1][k] for p in scored) / n if n else None
                                 for k in ("brier", "surprise")})
    return dict(counts=counts, metrics=metrics, predictions=predictions)
