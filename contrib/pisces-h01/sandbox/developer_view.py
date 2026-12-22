"""An opt-in local administrator view of Pisces's stored DeepSeek API field.

This reader has no provider, Slack, network, worker or launch operation. The
separate permission is pinned to an identity and its original audience, not
to an execution lease. The only payload returned is one checked UTF-8 field.
"""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

from pisces_h01.codec import canonical, fields, hashed, require, uid
from pisces_h01.config import private, write_private
from pisces_h01.continuity.journal import integer
from pisces_h01.continuity.policy import Grant

from . import managed_period as owner
from . import period_observer as observer
from . import period_pair, period_status, vault

CONFIG = Path("/etc/pisces-developer-view")
SCHEMA = "pisces.developer.deepseek/1"
LIMIT = 1024 * 1024


def _json(obj):
    return (canonical(obj) + "\n").encode()


@contextmanager
def _permission_lock(edit):
    """Serialize permission edits without acquiring a runtime or mailbox lock."""
    if edit:
        CONFIG.mkdir(mode=0o700, exist_ok=True)
    require(CONFIG.resolve(strict=True) == CONFIG, "config_location")
    fd = os.open(private(CONFIG, True), os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if edit else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def _identity(slot, base, guard, current):
    path, info, g = current
    carry = info.get("carry") or {}
    target = observer.audience()
    require(
        path.parent == base
        and path.name == "v2-" + uid(g.id)
        and info["original_guard"] == hashed(guard)
        and info["schema"] == owner.HANDOVER
        and g.purpose == "private"
        and g.paired_dm
        and g.flash_paid_micro is not None
        and carry.get("material") == period_pair.ORIGINAL
        and carry.get("target") == target
        and not os.path.lexists(path / "owner-revoked")
        and not os.path.lexists(path / "returned"),
        "observer_scope",
    )
    return {
        "schema": SCHEMA,
        "slot": slot,
        "guard": hashed(guard),
        "root": uid(info["root"]),
        "target": target,
    }


def _select(base, current, generation):
    if generation is None or generation == current[1]["previous"] + 1:
        return current
    integer(generation, 1, current[1]["previous"])
    # current() already checked uniqueness, guard and root across the entire history.
    for path in base.glob("v2-*"):
        private(path, True)
        info = owner.read(path / "grant")
        if info["previous"] + 1 == generation:
            g = Grant.load(info["authority"])
            seal = owner.read(path / "sealed")
            require(
                seal["generation"] == generation
                and seal["stopped"] is True
                and seal["replay_matches"] is True
                and seal["root"] == info["root"],
                "historical_scope",
            )
            return path, info, g
    raise ValueError("period_missing")


def _field(base, selected, n):
    path, info, g = selected
    integer(n, 1, g.calls)
    b = owner.read(path / f"reservation-{n:03}")
    require(
        integer(b["ordinal"], 1) == n
        and b["grant"] == g.id
        and b["policy"] == g.fingerprint
        and b["provider"] == "deepseek"
        and b["role"] == "monolith",
        "request_scope",
    )
    request = uid(b["request"])
    row = owner.read(path / f"owner-{n:03}", LIMIT)
    fields(
        row, ("schema", "target", "n", "grant", "request", "state", "text", "receipt", "proof"), ("mask",)
    )
    proof = row.pop("proof")
    require(
        proof == hashed(row)
        and row["schema"] == observer.VERBATIM
        and row["target"] == info["carry"]["target"]
        and integer(row["n"], 1) == n
        and row["grant"] == g.id
        and row["request"] == request
        and "mask" not in row,
        "projection_scope",
    )
    text, mask = observer.visible(row["text"])
    require(mask is None and text == row["text"], "unavailable")
    data = text.encode("utf-8")
    receipt = path / f"receipt-{n:03}"
    if row["state"] == "partial":
        require(
            row["receipt"] is None
            and data
            and not os.path.lexists(receipt)
            and not os.path.lexists(path / "sealed")
            and period_status.locked(base, path),
            "not_live",
        )
    else:
        r = owner.read(receipt)
        require(
            row["state"] in ("complete", "empty")
            and bool(data) == (row["state"] == "complete")
            and row["receipt"] == hashed(r)
            and r["request"] == request
            and r["grant"] == g.id
            and r["provider"] == "deepseek"
            and observer.returned(r)
            and integer(r["protocol"]["counts"]["reasoning"], 0) == len(data),
            "receipt_mismatch",
        )
    return row["state"], data


def _index(base, selected):
    path, info, g = selected
    rows = []
    for n in range(1, g.calls + 1):
        if not os.path.lexists(path / f"owner-{n:03}"):
            continue
        try:
            state, data = _field(base, selected, n)
            rows.append({"n": n, "state": state, "bytes": len(data)})
        except (ValueError, KeyError, TypeError, RuntimeError, OSError):
            rows.append({"n": n, "state": "unavailable"})
    return _json({"generation": info["previous"] + 1, "entries": rows})


def execute(slot, mode, *, generation=None, n=None):
    """Local root authority only. Neither duration nor spend can be changed here."""
    require(os.getuid() == os.geteuid() == 0 and vault.NAME.fullmatch(slot), "operator_only")
    require(mode in ("enable", "disable", "status", "list", "read", "partial"), "mode")
    require(
        (n is not None) == (mode in ("read", "partial"))
        and (generation is None or mode in ("list", "read", "partial")),
        "selection",
    )
    if generation is not None:
        integer(generation, 1)
    if n is not None:
        integer(n, 1)
    policy = CONFIG / (slot + ".json")
    disabled = _json({"enabled": False})
    if mode in ("disable", "status") and not os.path.lexists(CONFIG):
        return disabled
    with _permission_lock(mode in ("enable", "disable")):
        exists = os.path.lexists(policy)
        if mode == "disable":
            # Revocation must work even when the identity or device is offline.
            if exists:
                private(policy).unlink()
                vault.sync_dir(CONFIG)
            return disabled
        if not exists and mode == "status":
            return disabled
        require(exists or mode == "enable", "disabled")
        base, guard = vault.layout(slot)
        current = period_status.current(base, guard)
        require(current is not None, "no_identity")
        expected = _identity(slot, base, guard, current)
        if mode == "enable" and not exists:
            write_private(policy, _json(expected))
            vault.sync_dir(CONFIG)
        require(owner.read(policy, 2048) == expected, "permission_mismatch")
        if mode in ("enable", "status"):
            return _json(
                {
                    "enabled": True,
                    "generation": current[1]["previous"] + 1,
                    "expires": None,
                    "scope": "deepseek.monolith.reasoning_content",
                }
            )
        selected = _select(base, current, generation)
        require(_identity(slot, base, guard, selected) == expected, "different_owner")
        if mode == "list":
            result = _index(base, selected)
        else:
            state, result = _field(base, selected, n)
            require(state == ("partial" if mode == "partial" else "complete"), "wrong_state")
        require(
            owner.read(policy, 2048) == expected
            and _identity(slot, base, guard, selected) == expected
            and _identity(slot, base, guard, current) == expected,
            "revoked",
        )
        return result
