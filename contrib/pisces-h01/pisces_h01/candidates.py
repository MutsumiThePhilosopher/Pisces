"""A bounded pool of data, never commands. This module has no scheduling authority."""
from __future__ import annotations

import json
import re

from . import soma, world
from .codec import Rejected, canonical, key, public_data
from .store import rows, value

WEIGHTS = {"relevance": .30, "surprise": .25, "information_value": .20,
           "age": .15, "concern": .10, "cost": -.20, "repeat": -.20}
SCORER = "normalized/1"
LIMIT = 64
DAY = 86400000


def _terms(data):
    # No prompt text is persisted or interpreted. Only exact overlapping tokens
    # (including two-character CJK shingles) influence the lexical score.
    words = set(re.findall(r"[\w.-]{3,48}", data[:8192].casefold()))
    for phrase in re.findall("[\u3400-\u9fff]{2,}", data[:8192]):
        words.update(phrase[i:i+2] for i in range(len(phrase)-1))
    return words


def _tokens(store, trigger):
    db = store.db
    ids = [r[0] for r in db.execute("""
        SELECT id FROM steps WHERE branch=? AND visible AND kind IN
        ('thought','action','observation','message') ORDER BY seq DESC LIMIT 4""",
        (store.control.root,))]
    if trigger and trigger not in ids:
        ids.insert(0, trigger)
    terms = set()
    for sid in ids:
        try:
            row = store.adapter.original(db, sid)
            if isinstance(row.get("content"), str):
                terms.update(_terms(row["content"]))
        except Rejected:
            continue
    return terms


def _cut(v, size=160):
    if isinstance(v, str) and len(v) > size:
        return v[:size] + "…"
    return v


def _belief(db, aid):
    r = db.execute("SELECT a.*,b.status,b.summary,b.incomplete,b.updated,b.revision_ref FROM atoms a "
                   "JOIN beliefs b ON b.atom=a.id WHERE a.id=?", (aid,)).fetchone()
    if not r:
        return {}
    a = world.from_row(r)
    if a["valid_to"] == world.END:
        # An open end is not a date. The internal sentinel would also
        # resemble a payment number to native prompt_redact.
        a["valid_to"] = None
    a["args"] = [_cut(x) for x in a["args"]]
    info = json.loads(r["summary"])
    paths = list(dict.fromkeys(info["direct"] + info["positive"] + info["negative"] +
                               info["opposition"]))[:12]
    sources = rows(db, """SELECT DISTINCT class,ref_step FROM evidence
                           WHERE id IN (SELECT value FROM json_each(?))
                           ORDER BY class,ref_step LIMIT 3""", (canonical(paths),))
    data = dict(prop=a, status=r["status"], incomplete=bool(r["incomplete"]),
                sources=sources, updated_ms=r["updated"], derived=bool(info["proofs"]))
    if any(info[k]["model_limited"] for k in ("positive_origin", "negative_origin")):
        data["model_inference"] = True
    return data


def _gather(r, now, *, include_soma):
    db, cfg = r.db, r.cfg
    # Interleave the most recent changes and the least attempted older issues.
    open_issues = {}
    for ordering in ("changed DESC,id", "attempts,created,id"):
        for row in rows(db, "SELECT * FROM issues WHERE status='open' AND next_eligible<=? "
                        "ORDER BY " + ordering + " LIMIT 10", (now,)):
            open_issues[row["id"]] = row
    for issue in open_issues.values():
        d = json.loads(issue["detail"])
        kind = issue["kind"]
        if kind == "prediction_error" and not cfg["error_candidates"]:
            continue
        if kind in ("prediction_error", "coverage_gap"):
            detail = {k: d[k] for k in ("prediction", "target", "status", "reason",
                                        "sample_at", "actual", "brier", "surprise")}
            detail["basis"] = [b["atom"] for b in d.get("basis", [])[:2]]
            detail["readings"] = []
            for sid in d["evidence"][:2]:
                obs = value(db, "SELECT detail FROM observations WHERE id=?", (sid,))
                if obs:
                    detail["readings"].append({k: _cut(v) for k, v in json.loads(obs).items()})
            target = key("target", d["target"])
        else:
            detail, target = _belief(db, issue["subject"]), issue["subject"]
        yield dict(kind=kind, target=target, refs=[issue["revision"], *json.loads(issue["refs"])[:5]],
                   data=detail, issue=issue["id"], created=issue["created"], changed=issue["changed"],
                   surprise=min(1., (d.get("surprise") or 0) / 4), info=.9, base=.65)
    for p in rows(db, """
            SELECT p.* FROM predictions p JOIN decisions d ON p.id=d.prediction
            WHERE d.status='pending' AND p.deadline>=? ORDER BY p.deadline,p.seq LIMIT 6""", (now,)):
        yield dict(kind="forecast", target=p["id"], refs=[p["id"]], created=p["created"],
                   expires=p["deadline"], data=dict(target=json.loads(p["target"]),
                   start=p["start"], deadline=p["deadline"], coverage=p["coverage"]),
                   info=.65, base=.4 if p["deadline"]-now > 60000 else .9)
    sample = soma.latest(db) if include_soma else None
    if sample:
        readings = sample["readings"]
        detail = {k: readings.get(k, {}).get("value", "unknown") for k in
                  ("calls_remaining", "free_bytes", "queue_depth", "running", "model")}
        detail.update(pressure=sample["pressure"], simulated=bool(sample["simulated"]))
        low = sample["pressure"] in ("low", "blocked")
        yield dict(kind="soma", target="internal", refs=[sample["id"]], created=sample["ts"],
                   data=detail, base=1 if low else .1, info=.65 if low else .2)
    if not cfg["background"]:
        return
    for obs in rows(db, """SELECT * FROM observations WHERE branch=? AND observed>=? AND covered
                          ORDER BY seq DESC LIMIT 6""", (r.control.root, now-DAY)):
        detail = json.loads(obs["detail"])
        yield dict(kind="observation", target=key(obs["matcher"], obs["object"]),
                   refs=[obs["id"]], data=dict(matcher=obs["matcher"], object=obs["object"],
                   reading={k: _cut(v) for k, v in detail.items()}, at=obs["occurred"]),
                   created=obs["observed"], expires=obs["observed"]+DAY, info=.45, base=.32)
    for a in rows(db, """SELECT b.* FROM beliefs b JOIN atoms a ON a.id=b.atom
                         WHERE b.status!='unknown' AND a.since<=? AND a.until>?
                         AND a.scope NOT LIKE 'child:%' ORDER BY updated DESC,b.rowid DESC LIMIT 14""",
                  (now, now)):
        detail = _belief(db, a["atom"])
        yield dict(kind="belief", target=a["atom"],
                   refs=[a["revision_ref"], *[s["ref_step"] for s in detail["sources"]]],
                   created=a["updated"], expires=detail["prop"]["valid_to"], data=detail,
                   info=.65 if detail["derived"] else .45, base=.35)
    for e in rows(db, """SELECT e.* FROM episodes e LEFT JOIN exposure x ON x.target=e.id
                         WHERE e.source!='observer_adopted'
                         ORDER BY IFNULL(x.shown,0),e.seq DESC LIMIT 10"""):
        yield dict(kind="episode", target=e["id"], refs=[e["id"], *json.loads(e["steps"])[:3]],
                   created=e["ended"], data=dict(topics=json.loads(e["topics"]),
                   interval=[e["started"], e["ended"]], linked=json.loads(e["linked"])[:3],
                   then=json.loads(e["basis"])[:2], source=e["source"]), info=.45, base=.15,
                   concern=.5 if json.loads(e["goals"]) else 0)
    for entry in rows(db, """SELECT r.* FROM relations r JOIN accounts a ON r.account=a.id
                             WHERE r.active AND a.visible ORDER BY r.rowid DESC LIMIT 6"""):
        yield dict(kind="relation", target=entry["id"], refs=[entry["id"], entry["message"]],
                   created=entry["created"], data=dict(kind=entry["kind"], account=entry["account"],
                   value=entry["value"], source=entry["source"], grants_permission=False),
                   info=.25, base=.1, concern=.6 if entry["kind"] == "commitment" else 0)


def rank(runtime, trigger, pressure, *, include_soma=True):
    db, now = runtime.db, runtime.now()
    context = _tokens(runtime.store, trigger)
    ranked, by_id = [], {}
    for candidate in _gather(runtime, now, include_soma=include_soma):
        kind, target = candidate["kind"], candidate["target"]
        cid = key("candidate", kind, target)
        if cid in by_id:
            by_id[cid]["merged"] += 1
            continue
        try:
            data = public_data(candidate["data"])
        except Rejected:
            continue
        created = candidate["created"]
        changed = candidate.get("changed", created)
        expires = candidate.get("expires")
        if expires and expires < now:
            continue
        refs = list(dict.fromkeys(candidate["refs"]))
        old = db.execute("SELECT * FROM exposure WHERE id=?", (cid,)).fetchone()
        repeated = bool(old and old["revision"] == refs[0])
        eligible = old["eligible"] if repeated else 0
        n = old["attempts"] if repeated else 0
        overlap = min(1., len(_terms(canonical(data)) & context) * .5)
        age = max(0, now - (old["shown"] if repeated else created))
        size = len(canonical(data).encode())
        inputs = dict(relevance=min(1., candidate["base"]+.5*overlap),
                      surprise=candidate.get("surprise", 0.), information_value=candidate["info"],
                      age=min(1., age/DAY), concern=candidate.get("concern", 0.),
                      cost=min(1., size/2000 + (.45 if pressure == "low" and kind != "soma" else 0.)),
                      repeat=min(1., n/3))
        inputs = {k: round(v, 5) for k, v in inputs.items()}
        record = dict(id=cid, kind=kind, target=target, refs=refs,
                      score=round(sum(inputs[k]*w for k, w in WEIGHTS.items()), 6),
                      inputs=inputs, changed=changed, expires_at=expires, eligible=eligible,
                      scope="identity", issue=candidate.get("issue"), merged=1,
                      reason="cooldown" if eligible > now else "rank")
        ranked.append(record)
        by_id[cid] = record
        record["_data"] = data
    ranked.sort(key=lambda c: (-c["score"], -c["changed"], c["id"]))
    # One lane for the oldest eligible unattended issue prevents starvation.
    overdue = [c for c in ranked if c["issue"] and c["inputs"]["age"] == 1
               and c["eligible"] <= now]
    if overdue and pressure != "low":
        oldest = min(overdue, key=lambda c: (c["eligible"], c["changed"], c["id"]))
        ranked.remove(oldest)
        ranked.insert(0, oldest)
        oldest["reason"] = "age"
    return ranked[:LIMIT]
