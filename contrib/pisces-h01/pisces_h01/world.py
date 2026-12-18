"""Typed, extensible, time-scoped atoms. Positive and negative support share an atom."""
from __future__ import annotations

import json
from .codec import (Rejected, array, canonical, fields, flag, key, name, number, one, require,
                    text, timestamp, uid, unique_ids)
from .store import rows, value

END = 2**53-1
TYPES = {"entity", "text", "number", "integer", "boolean", "any"}
SOURCES = {"instrumented_observation": 1.0, "external_report": 0.6,
           "document_claim": 0.5, "model_inference": 0.3, "hypothesis": 0.0,
           "counterfactual": 0.0}

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
  id TEXT PRIMARY KEY, kind TEXT, label TEXT, created_ref TEXT, scope TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS aliases (
  id TEXT PRIMARY KEY, alias TEXT, namespace TEXT, entity TEXT, since INTEGER, until INTEGER,
  created_ref TEXT, status TEXT);
CREATE INDEX IF NOT EXISTS alias_lookup ON aliases(namespace,alias);
CREATE TABLE IF NOT EXISTS mappings (
  id TEXT PRIMARY KEY, source TEXT, target TEXT, reason TEXT, active INTEGER, withdrawn_by TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS current_mapping ON mappings(source) WHERE active=1;
CREATE TABLE IF NOT EXISTS predicates (
  name TEXT, version INTEGER, types TEXT, policy TEXT, created_ref TEXT,
  PRIMARY KEY(name,version));
CREATE TABLE IF NOT EXISTS atoms (
  id TEXT PRIMARY KEY, pred TEXT, version INTEGER, args TEXT,
  scope TEXT, perspective TEXT, since INTEGER, until INTEGER, family TEXT, relevant INTEGER);
CREATE INDEX IF NOT EXISTS atom_lookup ON atoms(scope,perspective,pred,version,args);
CREATE INDEX IF NOT EXISTS live_intervals ON atoms(scope,perspective,pred,until,since)
  WHERE relevant=1;
CREATE INDEX IF NOT EXISTS live_family ON atoms(scope,perspective,pred,family,until,since)
  WHERE relevant=1;
CREATE TABLE IF NOT EXISTS evidence (
  id TEXT PRIMARY KEY, atom TEXT, polarity INTEGER, class TEXT, source_id TEXT, origin TEXT,
  strength REAL, ref_step TEXT, created_ref TEXT, observed INTEGER, access_scope TEXT,
  active INTEGER, withdrawn_by TEXT, reason TEXT, owner TEXT, grounds TEXT);
CREATE INDEX IF NOT EXISTS evidence_on ON evidence(atom,active);
CREATE INDEX IF NOT EXISTS evidence_ref ON evidence(ref_step);
CREATE INDEX IF NOT EXISTS evidence_origin ON evidence(origin);
CREATE INDEX IF NOT EXISTS grounded_claims ON evidence(class,atom) WHERE class='model_inference';
CREATE TABLE IF NOT EXISTS measurements (
  channel TEXT PRIMARY KEY, last_id TEXT, last_at INTEGER, last_seq INTEGER);
INSERT OR IGNORE INTO predicates VALUES
  ('class.subclass',1,'["entity","entity"]','open','builtin'),
  ('object.is_a',1,'["entity","entity"]','open','builtin'),
  ('file.exists',1,'["text"]','open','builtin'),
  ('file.sha256',1,'["text","text"]','exclusive_last','builtin'),
  ('file.field',1,'["text","text","any"]','exclusive_last','builtin'),
  ('resource.value',1,'["text","number"]','exclusive_last','builtin'),
  ('event.occurred',1,'["text","text","text"]','open','builtin'),
  ('account.sent',1,'["entity","entity"]','open','builtin'),
  ('message.claims',1,'["entity","text"]','open','builtin'),
  ('possibly_refers_to',1,'["entity","entity"]','open','builtin');
"""


def interval(p):
    start, end = timestamp(p.get("valid_from", 0)), timestamp(p.get("valid_to", END))
    require(start < end, "empty_interval")
    return start, end


def arg(v, expected="any", db=None):
    if type(v) is dict:
        fields(v, ["entity"])
        name(v["entity"])
        if db is not None:
            require(value(db, "SELECT 1 FROM entities WHERE id=?", (v["entity"],)), "unknown_entity")
        actual = "entity"
    elif type(v) is str:
        text(v, 512)
        actual = "text"
    elif type(v) is bool:
        actual = "boolean"
    else:
        number(v, -(2**53 - 1))
        actual = "integer" if type(v) is int else "number"
    require(expected in ("any", actual) or (expected == "number" and actual == "integer"),
            "argument_type")
    return v


def signature(db, pred, version):
    row = db.execute("SELECT types,policy FROM predicates WHERE name=? AND version=?",
                     (pred, version)).fetchone()
    require(row, "unregistered_predicate")
    return json.loads(row["types"]), row["policy"]


def atom(p, db=None):
    fields(p, ["predicate", "args"],
           ["version", "scope", "perspective", "valid_from", "valid_to"])
    pred = name(p["predicate"])
    args = array(p["args"], 16, 1)
    version = number(p.get("version", 1), 1, 100000, integer=True)
    since, until = interval(p)
    scope, perspective = name(p.get("scope", "world")), name(p.get("perspective", "self"))
    types = ["any"] * len(args) if db is None else signature(db, pred, version)[0]
    require(len(types) == len(args), "arity")
    for v, t in zip(args, types):
        arg(v, t, db)
    require(len(canonical(args).encode()) <= 4096, "arguments_size")
    return dict(predicate=pred, version=version, args=args, scope=scope, perspective=perspective,
                valid_from=since, valid_to=until)


def atom_id(a):
    return key("atom", a)


def insert_atom(db, p):
    a = atom(p, db)
    sid = atom_id(a)
    policy = signature(db, a["predicate"], a["version"])[1]
    family = key(a["version"], a["args"][:-1] if policy == "exclusive_last" else a["args"])
    db.execute("INSERT INTO atoms VALUES(?,?,?,?,?,?,?,?,?,1) ON CONFLICT(id) DO UPDATE SET relevant=1",
               (sid, a["predicate"], a["version"], canonical(a["args"]), a["scope"],
                a["perspective"], a["valid_from"], a["valid_to"], family))
    return sid


def from_row(r):
    return dict(predicate=r["pred"], version=r["version"], args=json.loads(r["args"]),
                scope=r["scope"], perspective=r["perspective"],
                valid_from=r["since"], valid_to=r["until"])


def validate(op, p, db=None):
    if op == "entity":
        fields(p, ["id", "kind", "label"], ["scope"])
        name(p["id"])
        name(p["kind"])
        text(p["label"], 160)
        name(p.get("scope", "world"))
        require(p["kind"] not in ("account", "message", "runtime")
                and not p["id"].startswith(("acct:", "msg:", "system:")), "reserved_entity")
        if db is not None:
            require(not value(db, "SELECT 1 FROM entities WHERE id=?", (p["id"],)), "entity_exists")
    elif op == "alias":
        fields(p, ["entity", "alias", "namespace"], ["valid_from", "valid_to"])
        arg({"entity": p["entity"]}, "entity", db)
        name(p["namespace"])
        text(p["alias"], 128)
        interval(p)
    elif op == "predicate":
        fields(p, ["name", "types"], ["version", "policy"])
        pred = name(p["name"])
        for t in array(p["types"], 16, 1):
            one(t, TYPES, "argument_type")
        policy = one(p.get("policy", "open"), ("open", "exclusive_last"))
        require(policy != "exclusive_last" or len(p["types"]) >= 2, "exclusive_key")
        version = number(p.get("version", 1), 1, 100000, integer=True)
        if db is not None:
            previous = value(db, "SELECT max(version) FROM predicates WHERE name=?", (pred,)) or 0
            require(previous + 1 == version, "predicate_version")
            require(not value(db, "SELECT 1 FROM predicates WHERE name=? AND created_ref='builtin'",
                              (pred,)), "reserved_predicate")
    elif op in ("claim", "withdraw", "revise"):
        required = ["reason"]
        if op != "claim":
            required.append("withdraw")
        if op != "withdraw":
            required.append("prop")
        fields(p, required, [] if op == "withdraw" else ["polarity", "grounds"])
        text(p["reason"], 320)
        if op != "claim":
            for evid in unique_ids(p["withdraw"], 16, 1):
                if db is not None:
                    require(value(db, "SELECT 1 FROM evidence WHERE id=? AND active AND owner='model'",
                                  (evid,)), "not_own_support")
        if op != "withdraw":
            a = atom(p["prop"], db)
            flag(p.get("polarity", True))
            if p.get("grounds"):
                require(a["predicate"] not in ("account.sent", "message.claims", "possibly_refers_to",
                        "event.occurred", "resource.value", "file.exists", "file.field", "file.sha256"),
                        "observation_or_attestation_required")
            for basis in unique_ids(p.get("grounds", []), 6):
                if db is not None:
                    prior = db.execute("SELECT a.* FROM atoms a JOIN beliefs b ON a.id=b.atom "
                                       "WHERE a.id=? AND b.status='supported' AND NOT b.incomplete",
                                       (basis,)).fetchone()
                    require(prior and prior["scope"] == a["scope"]
                            and prior["perspective"] == a["perspective"]
                            and prior["since"] <= a["valid_from"] and prior["until"] >= a["valid_to"],
                            "ungrounded")
    else:
        raise Rejected("world_op")


def validate_map(db, p):
    if "undo" in p:
        fields(p, ["undo", "reason"])
        require(value(db, "SELECT 1 FROM mappings WHERE id=? AND active", (uid(p["undo"]),)),
                "inactive_mapping")
    else:
        fields(p, ["source", "target", "reason"])
        src, dest = name(p["source"]), name(p["target"])
        kinds = [value(db, "SELECT kind FROM entities WHERE id=?", (i,)) for i in (src, dest)]
        require(src != dest and kinds[0] and kinds[0] == kinds[1]
                and kinds[0] not in ("account", "message"), "mapping_kind")
        require(not value(db, "SELECT 1 FROM mappings WHERE active AND source=?", (src,)),
                "already_mapped")
        require(src not in resolve(db, dest), "mapping_cycle")
    text(p["reason"], 320)


def resolve(db, entity):
    """Reversible identity hypothesis. The original typed arguments are never rewritten."""
    chain = [entity]
    for _ in range(32):
        dest = value(db, "SELECT target FROM mappings WHERE source=? AND active", (chain[-1],))
        if not dest:
            return chain
        chain.append(dest)
    raise Rejected("mapping_depth")


def declarations(db, b):
    p, sid = b["payload"], b["event_id"]
    op = p.get("op")
    if op == "entity":
        db.execute("INSERT INTO entities VALUES(?,?,?,?,?,'proposed')",
                   (p["id"], p["kind"], p["label"], sid, p.get("scope", "world")))
    elif op == "alias":
        db.execute("INSERT INTO aliases VALUES(?,?,?,?,?,?,?,'proposed')",
                   (sid, p["alias"], p["namespace"], p["entity"], *interval(p), sid))
    elif op == "predicate":
        db.execute("INSERT INTO predicates VALUES(?,?,?,?,?)",
                   (p["name"], p.get("version", 1), canonical(p["types"]), p.get("policy", "open"), sid))
    elif "undo" in p:
        db.execute("UPDATE mappings SET active=0,withdrawn_by=? WHERE id=?", (sid, p["undo"]))
    else:
        db.execute("INSERT INTO mappings VALUES(?,?,?,?,1,NULL)",
                   (sid, p["source"], p["target"], p["reason"]))


def entity_query(db, q):
    if "alias" in q:
        fields(q, ["alias", "namespace", "at"])
        at = timestamp(q["at"])
        return rows(db, "SELECT * FROM aliases WHERE alias=? AND namespace=? AND since<=? "
                        "AND until>? ORDER BY id", (text(q["alias"]), name(q["namespace"]), at, at))
    fields(q, ["entity"])
    entity = name(q["entity"])
    row = db.execute("SELECT * FROM entities WHERE id=?", (entity,)).fetchone()
    if not row:
        return {"entity": entity, "status": "unknown"}
    return dict(row, mapping=resolve(db, entity),
                aliases=rows(db, "SELECT * FROM aliases WHERE entity=? ORDER BY id", (entity,)),
                history=rows(db, "SELECT * FROM mappings WHERE source=? ORDER BY rowid", (entity,)))


def affected(db, prop):
    r = db.execute("SELECT scope,perspective,pred,id FROM atoms WHERE id=?", (prop,)).fetchone()
    return tuple(r)


def provide(db, b, prop, polarity, source, source_id, origin, reason, *, eid=None,
            ref=None, owner="operator", grounds=(), access="identity"):
    """Register one independent provenance path, including non-voting hypotheses."""
    aid = insert_atom(db, prop)
    principal = b["event_id"]
    db.execute("INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?,1,NULL,?,?,?)",
               (eid or principal, aid, int(polarity), source, source_id, origin, SOURCES[source],
                ref or b["causal_refs"][0], principal, b["observed_at"], access, reason, owner,
                canonical(list(grounds))))
    return affected(db, aid)


def revoke(db, b, ids):
    changes = set()
    for eid in ids:
        atom_id_ = value(db, "SELECT atom FROM evidence WHERE id=? AND active", (eid,))
        if atom_id_:
            db.execute("UPDATE evidence SET active=0,withdrawn_by=? WHERE id=?", (b["event_id"], eid))
            changes.add(affected(db, atom_id_))
    return changes


def revise(db, b):
    p = b["payload"]
    changed = revoke(db, b, p.get("withdraw", []))
    if "prop" not in p:
        return changed
    if b["producer"] == "model":
        grounds = p.get("grounds", [])
        kind = "model_inference" if grounds else "hypothesis"
        changed.add(provide(db, b, p["prop"], p.get("polarity", True), kind, "monolith",
                            key("model", sorted(grounds)), p["reason"], owner="model", grounds=grounds))
    else:
        changed.add(provide(db, b, p["prop"], p["polarity"], p["class"], p["source_id"],
                            key(p["class"], p["source_id"]), p["reason"]))
    return changed


def measure(db, b, seq):
    """A probe supports a dated reading and a revocable 'latest' conclusion."""
    p = b["payload"]
    detail = p["detail"]
    if not p["covered"] or "interval_start" in detail:
        return set()
    obj, kind = p["object"], p["matcher"]
    if kind == "event/v1":
        facts = [("event.occurred", [detail["topic"], obj, detail["value"]], True)]
    elif kind == "file/v1":
        facts = [("file.exists", [obj], detail["exists"])]
        if "sha256" in detail:
            facts.append(("file.sha256", [obj, detail["sha256"]], True))
        if "field" in detail and "value" in detail:
            facts.append(("file.field", [obj, detail["field"], detail["value"]], True))
    elif kind == "resource/v1":
        facts = [("resource.value", [obj, detail["value"]], True)]
    else:
        return set()
    sid, at = b["event_id"], b["occurred_at"]
    scope = "world" if b["branch_id"] == b["identity_id"] else "child:" + b["branch_id"]
    changes = set()
    if kind == "file/v1":
        # A newer absence or changed digest invalidates previously cached
        # fields even if this probe did not read them. Retain all dated samples.
        last_hash = key(scope, "file.sha256", [obj])
        latest = db.execute("""
            SELECT a.args,m.last_at,m.last_seq FROM measurements m
            JOIN evidence e ON e.id=m.last_id JOIN atoms a ON a.id=e.atom
            WHERE m.channel=?""", (last_hash,)).fetchone()
        if latest and (at, seq) > (latest["last_at"], latest["last_seq"]) and (
                json.loads(latest["args"])[1] != detail.get("sha256")):
            for entry in rows(db, """
                SELECT m.last_id,m.channel FROM measurements m JOIN evidence e ON m.last_id=e.id
                JOIN atoms a ON a.id=e.atom WHERE a.scope=? AND a.pred IN ('file.sha256','file.field')
                AND json_extract(a.args,'$[0]')=? AND m.last_at<=?""", ("latest:" + scope, obj, at)):
                changes.update(revoke(db, b, [entry["last_id"]]))
                db.execute("DELETE FROM measurements WHERE channel=?", (entry["channel"],))
        latest_exists = db.execute("SELECT last_at,last_seq FROM measurements WHERE channel=?",
                                   (key(scope, "file.exists", [obj]),)).fetchone()
        stale = latest_exists and (at, seq) < tuple(latest_exists)
    else:
        stale = False
    for pred, args, sign in facts:
        channel = key(scope, pred, args if pred == "event.occurred" else
                      args[:2] if pred == "file.field" else args[:1])
        point = dict(predicate=pred, args=args, valid_from=at, valid_to=at+1, scope=scope)
        changes.add(provide(db, b, point, sign, "instrumented_observation", kind, channel,
                            "sample", eid=key(sid, "point", pred), ref=sid, owner="observer"))
        if pred == "event.occurred" or stale:
            continue
        last = db.execute("SELECT * FROM measurements WHERE channel=?", (channel,)).fetchone()
        if last and (last["last_at"], last["last_seq"]) >= (at, seq):
            continue
        if last:
            changes.update(revoke(db, b, [last["last_id"]]))
        current = dict(predicate=pred, args=args, scope="latest:" + scope)
        eid = key(sid, "latest", pred)
        changes.add(provide(db, b, current, sign, "instrumented_observation", kind, channel,
                            "latest reading", eid=eid, ref=sid, owner="observer"))
        db.execute("INSERT OR REPLACE INTO measurements VALUES(?,?,?,?)", (channel, eid, at, seq))
    return changes
