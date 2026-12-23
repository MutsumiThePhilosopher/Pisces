"""Versioned, authenticated extensions. Raw native step metadata is not authority."""
from __future__ import annotations

import hashlib
import hmac
import uuid

from . import ALGORITHM, EVENT, REQUEST
from .codec import (Rejected, canonical, fields, flag, key, name, number, one, public_data,
                    require, timestamp, uid, unique_ids)

# No control op, raw observation, budget or timestamp in the model vocabulary.
PROPOSALS = {
    "entity": "entity.proposed", "alias": "entity.proposed",
    "predicate": "predicate.proposed", "claim": "belief.proposed",
    "withdraw": "belief.proposed", "revise": "belief.proposed",
    "register": "prediction.registered", "cancel": "prediction.cancelled",
    "episode": "episode.linked", "relation": "relation.changed",
    "imagine": "counterfactual.proposed", "respond": "attention.response",
}
OBSERVERS = {"observation.recorded", "soma.sampled", "clock.advanced", "web.received"}
OPERATIONS = {
    "branch.bound", "branch.indexed", "authority.changed", "rule.changed",
    "entity.mapped", "evidence.changed", "relation.changed", "predicate.proposed",
    "prediction.cancelled", "request.refused", "library.offered", "web.requested",
    "experience.adopted",
}
EFFECTS = {"belief.revised", "prediction.resolved", "issue.changed"}
ATTENTION = {"attention.selected", "attention.presented", "attention.wake"}
KINDS = {
    "model": set(PROPOSALS.values()), "observer": OBSERVERS, "operator": OPERATIONS,
    "engine": EFFECTS, "selector": ATTENTION,
}
_BASE = ("schema", "kind", "event_id", "identity_id", "branch_id", "mode", "causal_refs",
         "occurred_at", "observed_at", "producer", "algorithm", "config_hash", "limits", "payload")


def request(operation, data, root, refs, request_id=None):
    """Unauthenticated proposals cannot become observations through replay."""
    require(len(canonical(data).encode()) <= 16384, "proposal_size")
    return {"type": "h01.request", "source": "monolith", "schema": REQUEST,
            "step_id": uid(request_id) if request_id else str(uuid.uuid4()),
            "root": uid(root), "op": one(operation, PROPOSALS), "data": public_data(data),
            "refs": unique_ids(refs, minimum=1)}


def read_request(row, root):
    fields(row, ("type", "source", "schema", "step_id", "root", "op", "data", "refs", "ts"),
           ("run_id",))
    require(row["schema"] == REQUEST and row["type"] == "h01.request"
            and row["source"] == "monolith" and row["root"] == root, "proposal")
    require(len(canonical(row).encode()) <= 20000, "proposal_size")
    return request(row["op"], row["data"], root, row["refs"], row["step_id"])


def event_id(root, category, *inputs):
    return key(root, ALGORITHM, category, *inputs)


def _signature(secret, body):
    return hmac.new(secret, canonical(body).encode(), hashlib.sha256).hexdigest()


def make(control, kind, producer, payload, refs, observed_at, *, occurred_at=None,
         branch=None, simulation=False, eid=None, config_hash=None, limits=None):
    body = dict(schema=EVENT, algorithm=ALGORITHM, kind="h01." + kind, producer=producer,
                identity_id=control.root, branch_id=branch or control.root,
                mode="simulation" if simulation else "actual", causal_refs=list(dict.fromkeys(refs)),
                occurred_at=observed_at if occurred_at is None else occurred_at,
                observed_at=observed_at, event_id=eid or str(uuid.uuid4()), payload=payload,
                config_hash=config_hash or control.hash,
                limits=limits or {k: control.cfg[k] for k in ("revision", "rule_work_limit")})
    _validate(control, body)
    public_data(body)
    return dict(body, type="h01", source="pisces-h01", step_id=body["event_id"],
                seal=_signature(control.secret, body))


def _validate(control, body):
    fields(body, _BASE)
    require(body["schema"] == EVENT and body["algorithm"] == ALGORITHM, "event_version")
    require(body["identity_id"] == control.root, "foreign_identity")
    uid(body["branch_id"])
    one(body["mode"], ("simulation", "actual"))
    kind = name(body["kind"])
    producer = one(body["producer"], KINDS)
    require(kind.startswith("h01.") and kind[4:] in KINDS[producer], "wrong_producer")
    if body["mode"] == "simulation":
        require(kind == "h01.counterfactual.proposed" and body["branch_id"] != control.root,
                "simulation_only")
    else:
        require(kind != "h01.counterfactual.proposed", "hypothesis_only")
    require(uid(body["event_id"]) not in unique_ids(body["causal_refs"], 192, 1),
            "circular_reference")
    require(timestamp(body["occurred_at"]) <= timestamp(body["observed_at"]), "future_event")
    require(len(name(body["config_hash"])) == 64, "config_hash")
    limits = fields(body["limits"], ["revision", "rule_work_limit"])
    flag(limits["revision"])
    number(limits["rule_work_limit"], 1, 50000, integer=True)
    require(type(body["payload"]) is dict and len(canonical(body).encode()) < 128 * 1024,
            "event_size")


def verify(control, row):
    fields(row, _BASE + ("type", "source", "step_id", "ts", "seal"))
    require(row["type"] == "h01" and row["source"] == "pisces-h01"
            and row["event_id"] == row["step_id"], "envelope")
    body = {k: row[k] for k in _BASE}
    seal = row["seal"]
    require(isinstance(seal, str) and seal.isascii()
            and hmac.compare_digest(seal, _signature(control.secret, body)), "unauthenticated")
    _validate(control, body)
    return body


def effect(parent, category, payload, refs=()):
    """Deterministic publication key. No clock or external side effect during derivation."""
    if category not in EFFECTS:
        raise Rejected("effect_kind")
    source = parent["event_id"]
    eid = event_id(parent["identity_id"], category, source, payload)
    return {"kind": category, "producer": "engine", "eid": eid,
            "payload": payload, "refs": list(dict.fromkeys([source, *refs])),
            "observed_at": parent["observed_at"], "config_hash": parent["config_hash"],
            "limits": parent["limits"]}
