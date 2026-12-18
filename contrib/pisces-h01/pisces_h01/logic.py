"""Finite, typed, range-restricted Horn rules. No eval, implicit negation or new constants."""
from __future__ import annotations

from collections import defaultdict, deque
import json

from . import world
from .codec import Rejected, array, canonical, fields, flag, key, name, number, require, text
from .store import rows, value

SCHEMA = """
CREATE TABLE IF NOT EXISTS rules (
  id TEXT, version INTEGER, body TEXT, head TEXT, active INTEGER, created_ref TEXT,
  withdrawn_by TEXT, PRIMARY KEY(id, version));
CREATE TABLE IF NOT EXISTS justifications (
  id TEXT PRIMARY KEY, atom TEXT, polarity INTEGER, premises TEXT, rule TEXT, version INTEGER,
  active INTEGER, created_ref TEXT, changed_ref TEXT);
CREATE INDEX IF NOT EXISTS justifications_on ON justifications(atom,active);
"""

X, Y, Z = ({"var": v} for v in "xyz")
BUILTIN = {
    "builtin.transitive": {
        "body": [{"predicate": "class.subclass", "args": [X, Y]},
                 {"predicate": "class.subclass", "args": [Y, Z]}],
        "head": {"predicate": "class.subclass", "args": [X, Z]}},
    "builtin.inheritance": {
        "body": [{"predicate": "object.is_a", "args": [X, Y]},
                 {"predicate": "class.subclass", "args": [Y, Z]}],
        "head": {"predicate": "object.is_a", "args": [X, Z]}},
}


def validate(db, rule):
    fields(rule, ["id", "version", "reason"], ["body", "head", "withdraw"])
    rid = name(rule["id"])
    require(not rid.startswith("builtin."), "reserved_rule")
    v = number(rule["version"], 1, 100000, integer=True)
    text(rule["reason"], 320)
    if flag(rule.get("withdraw", False)):
        require("body" not in rule and "head" not in rule and
                value(db, "SELECT active FROM rules WHERE id=? AND version=?", (rid, v)),
                "inactive_rule")
        return
    last = value(db, "SELECT max(version) FROM rules WHERE id=?", (rid,)) or 0
    require(v == last + 1 and "body" in rule and "head" in rule, "rule_version")
    require(value(db, "SELECT count(*) FROM rules WHERE active") < 128, "rule_limit")
    types = {}
    body = array(rule["body"], 6, 1)
    for i, lit in enumerate([*body, rule["head"]]):
        fields(lit, ["predicate", "args"], ["version", "polarity"])
        pred = name(lit["predicate"])
        v = number(lit.get("version", 1), 1, 100000, integer=True)
        flag(lit.get("polarity", True))
        signature, _ = world.signature(db, pred, v)
        args = array(lit["args"], 16, 1)
        require(len(args) == len(signature), "rule_arity")
        for t, arg in zip(signature, args):
            if isinstance(arg, dict) and "var" in arg:
                fields(arg, ["var"])
                var = name(arg["var"], 32)
                require(i < len(body) or var in types, "unbound_head")
                if var in types and types[var] != "any":
                    require(t == "any" or t == types[var], "variable_type")
                else:
                    types[var] = t
            else:
                world.arg(arg, t, db)
    require(sum(len(canonical(lit).encode()) for lit in body + [rule["head"]]) <= 8000, "rule_size")


def change_rule(db, b):
    p, sid = b["payload"], b["event_id"]
    rid = p["id"]
    old = db.execute("SELECT * FROM rules WHERE id=? AND active", (rid,)).fetchone()
    predicates = set()
    if old:
        db.execute("UPDATE rules SET active=0,withdrawn_by=? WHERE id=? AND active", (sid, rid))
        predicates.add(json.loads(old["head"])["predicate"])
    if not p.get("withdraw"):
        db.execute("INSERT INTO rules VALUES(?,?,?,?,1,?,NULL)",
                   (rid, p["version"], canonical(p["body"]), canonical(p["head"]), sid))
        predicates.update(lit["predicate"] for lit in p["body"] + [p["head"]])
    changes = set()
    for pred in predicates:
        changes.update(tuple(x) for x in db.execute(
            "SELECT DISTINCT scope,perspective,pred,NULL FROM atoms WHERE pred=?", (pred,)))
    return changes


def all_rules(db):
    result = [dict(id=rid, version=1, **spec) for rid, spec in BUILTIN.items()]
    for r in rows(db, "SELECT * FROM rules WHERE active ORDER BY id"):
        result.append(dict(id=r["id"], version=r["version"],
                           body=json.loads(r["body"]), head=json.loads(r["head"])))
    return result


def component(db, rules, scope, perspective, seeds):
    """Undirected dependencies include upstream co-premises and affected downstream rules."""
    edges = defaultdict(set)
    for rule in rules:
        head = rule["head"]["predicate"]
        for literal in rule["body"]:
            other = literal["predicate"]
            edges[head].add(other)
            edges[other].add(head)
    # A model-supported link is a restricted ground rule. Include old
    # links too during withdrawal so a retracted support can't strand a proof.
    for left, right in db.execute("""
        SELECT DISTINCT a.pred,p.pred FROM evidence e JOIN atoms a ON a.id=e.atom
        JOIN json_each(e.grounds) g JOIN atoms p ON p.id=g.value
        WHERE a.scope=? AND a.perspective=? AND e.class='model_inference'""", (scope, perspective)):
        edges[left].add(right)
        edges[right].add(left)
    reached = set(seeds)
    linked = any(edges.get(pred) for pred in reached)
    queue = deque(sorted(seeds))
    while queue:
        for pred in sorted(edges[queue.popleft()] - reached):
            reached.add(pred)
            queue.append(pred)
    return reached, linked


def _index(lit):
    return lit["predicate"], lit.get("version", 1), int(lit.get("polarity", True))


def _bind(lit, atom, binding):
    result = binding.copy()
    for pattern, arg in zip(lit["args"], atom["args"]):
        if type(pattern) is dict and "var" in pattern:
            pattern = result.setdefault(pattern["var"], arg)
        if canonical(pattern) != canonical(arg):
            return None
    return result


class _Limit(Exception):
    pass


class Closure:
    """Re-ground one changed component from base evidence. Cycles cannot start themselves."""

    def __init__(self, budget, db, atoms, rules, evidence):
        self.budget = budget
        self.db = db
        self.atoms = atoms
        self.proofs = {}
        self.roots = defaultdict(set)  # (atom id, sign) -> independent evidence ids
        self.strength = defaultdict(dict)
        self.known = defaultdict(dict)
        self.agenda = deque()
        self.watch = defaultdict(list)
        self.grounded = defaultdict(list)
        for rule in rules:
            for i, lit in enumerate(rule["body"]):
                self.watch[_index(lit)].append((rule, i))
        self.incomplete = False
        for e in evidence:
            if e["class"] == "model_inference":
                for premise in json.loads(e["grounds"]):
                    self.grounded[premise].append(e)
            elif e["strength"] > 0:
                self._add((e["atom"], e["polarity"]), {e["id"]: e["strength"]})

    def _spend(self):
        if self.budget[0] <= 0:
            raise _Limit()
        self.budget[0] -= 1

    def _add(self, node, credit):
        best = self.strength[node]
        improved = {eid: s for eid, s in credit.items() if s > best.get(eid, 0.)}
        if not improved:
            return
        best.update(improved)
        self.roots[node].update(improved)
        a = self.atoms[node[0]]
        self.known[a["predicate"], a["version"], node[1]][node] = a
        self.agenda.append(node)

    def _prove(self, node, premises, rule, version, ceiling=1.):
        jid = key("proof", node, premises, rule, version)
        self.proofs[jid] = (node[0], node[1], canonical(premises), rule, version)
        credit = {}
        for premise in premises:
            for eid, value in self.strength[premise].items():
                credit[eid] = max(credit.get(eid, 0.), min(ceiling, value))
        self._add(node, credit)

    def _join(self, rule, fixed, node, index, bindings, inputs, start, end):
        body = rule["body"]
        if index == len(body):
            lit = rule["head"]
            args = [bindings[p["var"]] if isinstance(p, dict) and "var" in p else p for p in lit["args"]]
            # A typed head narrows a JSON scalar ("any") from the body.
            # Non-matching values do not instantiate this rule.
            signature, _ = world.signature(self.db, lit["predicate"], lit.get("version", 1))
            for arg, expected in zip(args, signature):
                try:
                    world.arg(arg, expected)
                except Rejected:
                    return
            first = self.atoms[node[0]]
            info = dict(predicate=lit["predicate"], args=args, version=lit.get("version", 1),
                        scope=first["scope"], perspective=first["perspective"],
                        valid_from=start, valid_to=end)
            aid = world.atom_id(info)
            if aid not in self.atoms:
                try:
                    world.insert_atom(self.db, info)
                except Rejected:
                    self.incomplete = True
                    return
                self.atoms[aid] = info
            self._prove((aid, int(lit.get("polarity", True))), inputs, rule["id"], rule["version"])
            return
        lit = body[index]
        possible = [node] if index == fixed else list(self.known[_index(lit)])
        for candidate in possible:
            self._spend()
            a = self.atoms[candidate[0]]
            lo, hi = max(start, a["valid_from"]), min(end, a["valid_to"])
            updated = _bind(lit, a, bindings)
            if updated is not None and lo < hi:
                self._join(rule, fixed, node, index + 1, updated, inputs + [candidate], lo, hi)

    def run(self):
        try:
            while self.agenda:
                self._spend()
                node = self.agenda.popleft()
                a = self.atoms[node[0]]
                for rule, fixed in self.watch[a["predicate"], a["version"], node[1]]:
                    self._join(rule, fixed, node, 0, {}, [], 0, world.END)
                if node[1]:
                    for e in self.grounded[node[0]]:
                        self._spend()
                        premises = [(p, 1) for p in json.loads(e["grounds"])]
                        if all(self.roots.get(p) for p in premises):
                            self._prove((e["atom"], e["polarity"]), premises, "model:" + e["id"], 1,
                                        e["strength"])
        except _Limit:
            self.incomplete = True
        return self
