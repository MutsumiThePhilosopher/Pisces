"""Belief-base revision over grounded Horn components, with retained proof history."""
from __future__ import annotations

from collections import defaultdict, deque
import heapq
import json

from . import issues, logic, world
from .codec import canonical, fields, hashed, require, timestamp, uid
from .events import effect
from .store import rows, stage, value

SCHEMA = """
CREATE TABLE IF NOT EXISTS beliefs (
  atom TEXT PRIMARY KEY, status TEXT, summary TEXT, incomplete INTEGER,
  revision_ref TEXT, updated INTEGER);
CREATE INDEX IF NOT EXISTS revised ON beliefs(updated);
CREATE TABLE IF NOT EXISTS revisions (
  atom TEXT, revision_ref TEXT, cause TEXT, seq INTEGER, ts INTEGER,
  previous TEXT, current TEXT, why TEXT, PRIMARY KEY(atom,revision_ref));
CREATE INDEX IF NOT EXISTS revised_by ON revisions(revision_ref);
"""


def status(positive, negative):
    if positive:
        return "contested" if negative else "supported"
    return "refuted" if negative else "unknown"


def _rivals(db, closure):
    """Sweep half-open intervals separately for each key. Never compare across contexts."""
    atoms = closure.atoms
    groups = defaultdict(list)
    policies = {}
    for aid, a in atoms.items():
        if not (closure.roots.get((aid, 1)) or closure.roots.get((aid, 0))):
            continue
        name = a["predicate"], a["version"]
        if name not in policies:
            policies[name] = world.signature(db, *name)[1]
        args = a["args"][:-1] if policies[name] == "exclusive_last" else a["args"]
        groups[name, canonical(args)].append((a["valid_from"], a["valid_to"], aid))
    result = defaultdict(list)
    for group in groups.values():
        live, ends = {}, []
        for lo, hi, aid in sorted(group):
            while ends and ends[0][0] <= lo:
                _, other = heapq.heappop(ends)
                del live[other]
            for other in live:
                if closure.budget[0] <= 0:
                    closure.incomplete = True
                    return result
                closure.budget[0] -= 1
                same = canonical(atoms[aid]["args"]) == canonical(atoms[other]["args"])
                result[aid].append((other, same))
                result[other].append((aid, same))
            heapq.heappush(ends, (hi, aid))
            live[aid] = True
    return result


def _weights(evidence, credit):
    # Source reliability heuristics, not probabilities. Repeated quotations
    # retain their own paths but do not multiply their origin's weight.
    independent = {}
    for eid, strength in credit.items():
        e = evidence[eid]
        origin = e["origin"]
        independent[origin] = max(independent.get(origin, 0), strength)
    return {"origins": sorted(independent), "weight": round(sum(independent.values()), 6),
            "model_limited": any(s < evidence[eid]["strength"] for eid, s in credit.items())}


def _proof_changes(db, affected, closure, cause):
    before = defaultdict(set)
    after = defaultdict(set)
    for r in db.execute("SELECT id,atom FROM justifications WHERE active "
                        "AND atom IN (SELECT value FROM json_each(?))",
                        (canonical(sorted(affected)),)):
        before[r["atom"]].add(r["id"])
    for jid, proof in sorted(closure.proofs.items()):
        after[proof[0]].add(jid)
        if jid not in before[proof[0]]:
            db.execute("""
                INSERT INTO justifications VALUES(?,?,?,?,?,?,1,?,?)
                ON CONFLICT(id) DO UPDATE SET active=1,changed_ref=excluded.changed_ref""",
                       (jid, *proof, cause, cause))
    for atom, proofs in before.items():
        for jid in sorted(proofs - after[atom]):
            db.execute("UPDATE justifications SET active=0,changed_ref=? WHERE id=?", (cause, jid))
    return after


def _neighborhood(db, scope, perspective, changed, rules):
    """Include all co-premises and temporal rivals without scanning the entire past.

    Head intervals are intersections. Disjoint intervals cannot participate in
    the same proof or dispute. Widen transitively so a long-lived premise's
    other justifications are retained. Rule edits seed every live interval.
    """
    seeds = {pred for pred, _ in changed}
    targets, linked = logic.component(db, rules, scope, perspective, seeds)
    params = [scope, perspective, canonical(sorted(targets))]
    predicate = """SELECT * FROM atoms WHERE relevant=1 AND scope=? AND perspective=?
        AND pred IN (SELECT value FROM json_each(?))"""
    lo, hi = 0, world.END
    if all(aid for _, aid in changed):
        bounds = list(db.execute("SELECT family,since,until FROM atoms WHERE id IN "
                                 "(SELECT value FROM json_each(?))",
                                 (canonical(sorted(aid for _, aid in changed)),)))
        lo, hi = min(b[1] for b in bounds), max(b[2] for b in bounds)
        if not linked:
            predicate += " AND family IN (SELECT value FROM json_each(?))"
            params.append(canonical(sorted({b[0] for b in bounds})))
    query = predicate + " AND until>? AND since<? ORDER BY id"
    # Avoid an unbounded walk through a chain of partially overlapping
    # intervals. A full live component is a conservative fallback.
    for attempt in range(9):
        if attempt == 8:
            lo, hi = 0, world.END
        atoms = {r["id"]: world.from_row(r) for r in db.execute(query, (*params, lo, hi))}
        new_lo = min((a["valid_from"] for a in atoms.values()), default=lo)
        new_hi = max((a["valid_to"] for a in atoms.values()), default=hi)
        if new_lo >= lo and new_hi <= hi:
            return atoms
        lo, hi = min(new_lo, lo), max(new_hi, hi)


def _changes(db, event, component, budget, rules):
    atoms = _neighborhood(db, *component, rules)
    ids = canonical(sorted(atoms))
    evidence = {r["id"]: r for r in rows(db, """
        SELECT * FROM evidence WHERE active AND atom IN (SELECT value FROM json_each(?))
        ORDER BY id""", (ids,))}
    base = defaultdict(list)
    for eid, e in evidence.items():
        base[e["atom"]].append(eid)
    closure = logic.Closure(budget, db, atoms, rules, evidence.values()).run()
    proofs = _proof_changes(db, atoms, closure, event["event_id"])
    overlap = _rivals(db, closure)
    ids = canonical(sorted(atoms))
    prior = {r["atom"]: json.loads(r["summary"]) for r in db.execute("""
        SELECT * FROM beliefs WHERE atom IN (SELECT value FROM json_each(?))""", (ids,))}
    for aid in sorted(atoms):
        positive = closure.roots[aid, 1]
        negative = closure.roots[aid, 0]
        disputes, opposing = [], set()
        for other, same in overlap[aid]:
            # A partial overlap disputes the shared interval, never
            # establishes support for the remainder of either interval.
            counter = closure.roots[other, 0 if same else 1]
            supporting = closure.roots[other, 1] if same else set()
            if positive and counter or negative and supporting:
                disputes.append(other)
                opposing.update(counter if positive else supporting)
        summary = dict(status="contested" if disputes else status(positive, negative),
                       positive=sorted(positive), negative=sorted(negative),
                       positive_origin=_weights(evidence, closure.strength[aid, 1]),
                       negative_origin=_weights(evidence, closure.strength[aid, 0]),
                       disputed_by=sorted(disputes), opposition=sorted(opposing),
                       direct=base[aid], proofs=sorted(proofs[aid]),
                       incomplete=closure.incomplete)
        if not base[aid] and not proofs[aid] and not closure.incomplete:
            # Keep the atom, revisions and proof history addressable. A new
            # evidence path or re-derived conclusion marks it relevant again.
            db.execute("UPDATE atoms SET relevant=0 WHERE id=?", (aid,))
        if prior.get(aid) != summary:
            yield aid, prior.get(aid), summary, evidence


def maintain(db, event, seq, changed):
    """Only affected predicate components are invalidated. Re-ground from direct bases."""
    if not changed or not event["limits"]["revision"]:
        return
    by_context = defaultdict(set)
    for scope, perspective, pred, aid in changed:
        by_context[scope, perspective].add((pred, aid))
    budget = [event["limits"]["rule_work_limit"]]
    rules = logic.all_rules(db)
    why = event["payload"].get("reason") or event["kind"]
    changes = []
    for (scope, perspective), seeds in sorted(by_context.items()):
        changes.extend(_changes(db, event, (scope, perspective, seeds), budget, rules))
    if not changes:
        return
    # A revision step commits to every delta. Its bounded preview links to
    # the complete deterministic per-proposition audit via revision_ref.
    diff, refs = [], []
    for aid, old, new, evidence in changes:
        diff.append(dict(atom=aid, before=(old or {}).get("status"), after=new["status"],
                         additions=sorted(set(new["proofs"]) - set((old or {}).get("proofs", []))),
                         removals=sorted(set((old or {}).get("proofs", [])) - set(new["proofs"])),
                         snapshot=hashed(new), incomplete=new["incomplete"]))
        for eid in new["positive"] + new["negative"] + new["opposition"]:
            if len(refs) < 64 and evidence[eid]["created_ref"] not in refs:
                refs.append(evidence[eid]["created_ref"])
    preview = [dict(d, additions=d["additions"][:8], removals=d["removals"][:8]) for d in diff[:32]]
    spec = effect(event, "belief.revised", dict(reason=why, changes=preview, count=len(diff),
                                               digest=hashed(diff)), refs)
    stage(db, spec)
    rev, now = spec["eid"], event["observed_at"]
    for aid, old, new, evidence in changes:
        db.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?)",
                   (aid, rev, event["event_id"], seq, now, canonical(old), canonical(new), why))
        db.execute("INSERT OR REPLACE INTO beliefs VALUES(?,?,?,?,?,?)",
                   (aid, new["status"], canonical(new), new["incomplete"], rev, now))
        sources = list(dict.fromkeys(evidence[s]["created_ref"] for s in
                                     new["positive"] + new["negative"] + new["opposition"]))[:16]
        for kind, active in (("conflict", new["status"] == "contested"),
                             ("incomplete", new["incomplete"])):
            if active or old and (old["status"] == "contested" or old["incomplete"]):
                issues.change(db, event, kind, aid, [rev, *sources],
                              dict(atom=aid, status=new["status"], revision=rev), opened=active)


def explain(db, atom, *, max_nodes=64):
    """Return a finite provenance graph, including inactive support and old revisions."""
    row = db.execute("SELECT * FROM atoms WHERE id=?", (uid(atom),)).fetchone()
    if not row:
        return {"atom": atom, "status": "unknown", "gap": "unregistered_atom"}
    todo, graph = deque([atom]), {}
    while todo and len(graph) < max_nodes:
        aid = todo.popleft()
        if aid in graph:
            continue
        a = db.execute("SELECT * FROM atoms WHERE id=?", (aid,)).fetchone()
        b = db.execute("SELECT * FROM beliefs WHERE atom=?", (aid,)).fetchone()
        summary = json.loads(b["summary"]) if b else dict(status="unknown", incomplete=True)
        proof = rows(db, "SELECT * FROM justifications WHERE atom=? ORDER BY id", (aid,))
        for p in proof:
            p["premises"] = json.loads(p["premises"])
            todo.extend(x[0] for x in p["premises"])
        todo.extend(summary.get("disputed_by", []))
        history = rows(db, "SELECT * FROM revisions WHERE atom=? ORDER BY seq,rowid", (aid,))
        for h in history:
            for k in ("previous", "current"):
                h[k] = json.loads(h[k])
        evidence = rows(db, "SELECT * FROM evidence WHERE atom=? ORDER BY observed,id", (aid,))
        for e in evidence:
            e["grounds"] = json.loads(e["grounds"])
        graph[aid] = dict(prop=world.from_row(a), summary=summary, evidence=evidence,
                          justifications=proof, history=history)
    return dict(atom=atom, status=graph[atom]["summary"]["status"], nodes=graph,
                truncated=bool(set(todo) - graph.keys()))


def query(db, q):
    """Exact-interval query or a point-in-time join over applicable evidence."""
    if "prop" not in q:
        return world.entity_query(db, q)
    fields(q, ["prop"], ["at"])
    a = world.atom(q["prop"])
    aid = world.atom_id(a)
    if "at" not in q:
        return explain(db, aid)
    at = timestamp(q["at"])
    require("valid_from" not in q["prop"] and "valid_to" not in q["prop"], "point_or_interval")
    positive, negative, relevant, incomplete = set(), set(), [], False
    matching = db.execute("""
        SELECT a.id,a.args,b.summary,b.revision_ref,p.policy FROM atoms a
        JOIN predicates p ON p.name=a.pred AND p.version=a.version
        LEFT JOIN beliefs b ON a.id=b.atom
        WHERE a.pred=? AND a.version=? AND a.scope=? AND a.perspective=?
        AND a.since<=? AND a.until>? ORDER BY a.id""",
        (a["predicate"], a["version"], a["scope"], a["perspective"], at, at))
    for r in matching:
        same = r["args"] == canonical(a["args"])
        if not same and (r["policy"] != "exclusive_last" or
                         canonical(json.loads(r["args"])[:-1]) != canonical(a["args"][:-1])):
            continue
        relevant.append(dict(atom=r["id"], revision=r["revision_ref"], same=same))
        if not r["summary"]:
            incomplete = True
            continue
        info = json.loads(r["summary"])
        incomplete |= info["incomplete"]
        if same:
            positive.update(info["positive"])
            negative.update(info["negative"])
        else:
            negative.update(info["positive"])
    evidence = rows(db, "SELECT * FROM evidence WHERE id IN (SELECT value FROM json_each(?)) "
                        "ORDER BY id", (canonical(sorted(positive | negative)),))
    return dict(prop=a, at=at, status=status(positive, negative), support=sorted(positive),
                counter=sorted(negative), incomplete=incomplete, sources=evidence, related=relevant)
