"""A signed transition manifest on the existing root, not a replacement guard.

Run only inside the sealed controller. Read-only inspection does not drain
proposals or invoke a provider. All provider authorities remain external.
"""
from __future__ import annotations

import hashlib
import os
import re

from pisces_h01 import ALGORITHM, budget
from pisces_h01.adapter import Adapter, plain_file
from pisces_h01.codec import fields, hashed, name, require
from pisces_h01.continuity.journal import change, integer, replay
from pisces_h01.continuity.ledger import quarantined
from pisces_h01.runtime import replay as h01_replay
from .archive_policy import EXTENDED

VERSION = "pisces.continuity.manifest/1"
TERMINAL = {"unit": {"completed", "rejected", "cancelled", "failed", "refused"},
            "action": {"rejected", "finished", "failed", "cancelled"},
            "part": {"sent", "simulated", "skipped", "failed", "reconciled"},
            "reply": {"sent", "no_reply", "reconciled", "skipped", "failed", "dropped", "simulated"}}


def unsettled(view):
    pending = {kind: [k for k, v in view.items(kind).items() if v.data["state"] not in states]
               for kind, states in TERMINAL.items() if kind != "unit"}
    units = {k: v.data for k, v in view.items("unit").items() if not quarantined(v.data)}
    pending["unit"] = [k for k, u in units.items() if u["state"] not in TERMINAL["unit"]]
    pending["unmetered"] = [k for k, u in units.items()
                            if u.get("accounting") in ("unknown", "partial", "reserved")]
    pending["migration"] = [k for k, v in view.items("migration").items()
                            if v.data["state"] == "prepared"]
    return pending


def anchor(control, length=None):
    with plain_file(Adapter(control).path) as f:
        left = size = os.fstat(f.fileno()).st_size if length is None else integer(length, 1)
        h = hashlib.sha256()
        while left:
            chunk = f.read(min(left, 262144))
            require(chunk, "short_root")
            h.update(chunk)
            left -= len(chunk)
    return {"bytes": size, "sha256": h.hexdigest()}


def check_guard(c, guard, view):
    fields(guard, ("version", "instance", "profile"))
    require(guard["version"] == ALGORITHM and re.fullmatch("[0-9a-f]{32}", guard["instance"])
            and c.cfg["h01_enabled"] and not c.cfg["external_delivery_enabled"]
            and c.cfg["identity_scope"] == "single_user"
            and view.instance in (None, guard["instance"]), "migration_identity")
    name(guard["profile"])
    return guard


def inspect(c, guard, generation):
    """Call on a stopped defensive copy. Old and new projections are discarded."""
    integer(generation, 1, EXTENDED)
    cap = budget.snapshot(c.directory)
    require(cap and cap["paused"] and not (c.identity/"run/dispatcher.token").exists()
            and not (c.identity/"run/step_pids").exists(), "not_stopped")
    view = replay(c)
    check_guard(c, guard, view)
    source = h01_replay(c)
    require(not any(source[k] for k in ("faults", "waiting", "ready", "pending", "unpublished")),
            "incomplete_history")
    previous = view.get("checkpoint", "latest")
    if previous:
        m = previous.data
        require(m["schema"] == VERSION and m["instance"] == guard["instance"]
                and m["root"] == c.root and m["guard_digest"] == hashed(guard)
                and m["generation"] <= generation and anchor(c, m["prefix"]["bytes"]) == m["prefix"],
                "manifest_mismatch")
    pending = unsettled(view)
    return {"generation": generation, "guard_digest": hashed(guard), "root": c.root,
            "prefix": anchor(c), "h01_digest": source["digest"], "steps": source["cursor"],
            "continuity_digest": view.checksum(), "epoch": view.epoch, "events": len(view.order),
            "pending": {k: len(v) for k, v in pending.items()}, "ready": not any(pending.values()),
            "automatic_resume": False, "new_calls": 0, "new_effects": 0}


def checkpoint(j, guard, generation, policy_version, domains, *, allowed=("codex",)):
    """One small journal checkpoint per stage; the outer vault still saves HOME only at drain."""
    check_guard(j.control, guard, j)
    from pisces_h01.continuity.policy import MIXED, PAIRED
    require(tuple(allowed) == ("codex",) or
            (tuple(allowed)==("codex","deepseek") and policy_version==MIXED and
             j._domain=="private" and tuple(domains)==PAIRED) or (j._domain == "synthetic" and
            set(allowed) <= {"codex", "deepseek"}), "provider_mismatch")
    integer(generation, 1, EXTENDED)
    j.refresh()
    prior = j.get("checkpoint", "latest")
    require(not prior or prior.data["generation"] < generation, "checkpoint_generation")
    m = dict(schema=VERSION, instance=guard["instance"], profile=guard["profile"],
             guard_digest=hashed(guard), root=j.control.root, version=ALGORITHM,
             policy=name(policy_version), generation=generation, prefix=anchor(j.control),
             epoch=j.epoch, frontier=j.frontier, cursor=j.cursor, state=j.checksum(),
             domains=sorted(set(domains)), allowed=list(allowed), unsettled=unsettled(j))
    return j.emit("runtime.checkpoint", [change("checkpoint", "latest", prior, m)], [j.frontier])
