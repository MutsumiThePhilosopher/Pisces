"""Disposable individual-world projection over an authorized synthetic event stream.

There is no persistent fact store and no I/O. ``at`` means the time at which
the record became available to this reader, not a retrospectively asserted
occurrence time. Production authentication and authorization must precede this
function; a caller-supplied source label is *not* proof of authority.
"""

from collections import defaultdict
from math import isfinite

from .contracts import Belief, Observation, Snapshot


_KINDS = frozenset(("observe", "revise", "retract", "revoke", "allow"))
_OWNERS = frozenset(("user", "operator"))
_DIRECT = _OWNERS | {"observer", "tool", "verified", "receipt", "tool_receipt"}
_MAX_LABEL = 160
_MAX_VALUE = 4096


def _label(x):
    return type(x) is str and 0 < len(x) <= _MAX_LABEL and bool(x.strip())


def _timestamp(x):
    return type(x) is int and x >= 0


def is_direct_source(source: str) -> bool:
    """Classification of *already admitted synthetic* sources, not authentication."""
    return type(source) is str and source in _DIRECT


def _validate(e):
    if not all(_label(x) for x in (e.ref, e.subject, e.scope, e.key, e.source)):
        raise ValueError("invalid observation label")
    if not _timestamp(e.at) or (e.valid_until is not None and (
        not _timestamp(e.valid_until) or e.valid_until <= e.at
    )):
        raise ValueError("invalid observation time")
    if type(e.confidence) not in (int, float) or not (0 <= e.confidence <= 1 and isfinite(e.confidence)):
        raise ValueError("invalid observation confidence")
    if type(e.kind) is not str or e.kind not in _KINDS:
        raise ValueError("invalid observation kind")
    if e.value is not None and (type(e.value) is not str or len(e.value) > _MAX_VALUE):
        raise ValueError("invalid observation value")
    if e.target_ref is not None and not _label(e.target_ref):
        raise ValueError("invalid observation target")
    if e.kind == "observe" and e.target_ref is not None:
        raise ValueError("observe cannot target earlier evidence")
    if e.kind in ("revise", "retract") and e.target_ref is None:
        raise ValueError("explicit evidence target required")
    if e.kind in ("retract", "revoke", "allow") and (e.value is not None or e.valid_until is not None):
        raise ValueError("control records cannot contain observations")
    if e.kind == "allow" and e.target_ref is not None:
        raise ValueError("allow applies to future observations of a key")


def _belief(subject, scope, key, rows, now):
    current = [e for e in rows if e.valid_until is None or now < e.valid_until]
    if not current:
        basis = rows
        value, status = None, "stale"
    else:
        direct = [e for e in current if is_direct_source(e.source) and e.confidence > 0]
        direct_values = {e.value for e in direct if e.value is not None}
        if len(direct_values) > 1:
            basis = [e for e in direct if e.value is not None]
            value, status = None, "conflict"
        elif len(direct_values) == 1:
            value, status = next(iter(direct_values)), "known"
            basis = [e for e in direct if e.value == value]
        elif direct:
            basis = direct
            value, status = None, "unknown"
        else:
            # Non-authoritative data may motivate checking, never assert a fact.
            basis = current
            value = None
            status = "attributed" if any(e.value is not None and e.confidence > 0 for e in basis) else "unknown"
    confidence = (min(e.confidence for e in basis) if status == "conflict"
                  else max(e.confidence for e in basis) if status in ("known", "attributed")
                  else 0.0)
    observed_at = max(e.at for e in basis)
    # The next time any cited support expires is a conservative review point.
    expiry = min((e.valid_until for e in basis if e.valid_until is not None), default=None)
    return Belief(subject, scope, key, value, status, tuple(e.ref for e in basis),
                  confidence, observed_at, expiry)


def project(events, *, subject: str, scope: str, now: int) -> Snapshot:
    """Replay in append/availability order, restricted to one subject/scope.

    The stream must already have passed a trusted source admission boundary.
    Exact duplicate events are idempotent. Conflicting IDs, backdated records,
    and cross-key/invalid revisions fail closed. Permission revocation removes
    evidence and dependent revisions from the projection, without purporting to
    erase the original event store. A later allow permits new observations only.
    """
    if not _label(subject) or not _label(scope) or not _timestamp(now):
        raise ValueError("invalid projection selector")

    seen = {}
    data = {}
    children = defaultdict(list)
    by_key = defaultdict(list)
    invalid = set()
    superseded = set()
    blocked = set()
    cursor = -1

    def invalidate(ref):
        # Descendant revisions cannot survive withdrawal of their dependency.
        pending = [ref]
        while pending:
            item = pending.pop()
            if item not in invalid:
                invalid.add(item)
                pending.extend(children[item])

    for e in events:
        if type(e) is not Observation:
            raise ValueError("invalid observation record")
        # No foreign-scope values, target metadata or errors enter the view.
        if e.subject != subject or e.scope != scope:
            continue
        if not _timestamp(e.at):
            raise ValueError("invalid observation time")
        if e.at > now:
            # A malformed later backdated event cannot leak into an earlier
            # snapshot. The valid visible prefix ends at the first future one.
            break
        _validate(e)
        if e.ref in seen:
            if seen[e.ref] != e:
                raise ValueError("conflicting observation id")
            continue
        if e.at < cursor:
            raise ValueError("retroactive availability time")
        seen[e.ref] = e
        cursor = e.at
        if e.kind in ("allow", "revoke") and e.source not in _OWNERS:
            raise ValueError("permission control requires admitted owner")
        if e.kind == "allow":
            blocked.discard(e.key)
            continue
        if e.kind == "revoke" and e.target_ref is None:
            blocked.add(e.key)
            for ref in by_key[e.key]:
                invalidate(ref)
            continue
        if e.key in blocked:
            # Do not silently retain denied raw material for later resurrection.
            continue
        if e.target_ref is not None:
            target = data.get(e.target_ref)
            if target is None or target.key != e.key or e.target_ref in invalid:
                raise ValueError("invalid evidence target")
            if e.source not in _OWNERS and e.source != target.source:
                raise ValueError("source cannot alter another source's evidence")
            if e.kind == "revise":
                if e.target_ref in superseded:
                    raise ValueError("revision targets superseded evidence")
                superseded.add(e.target_ref)
                children[e.target_ref].append(e.ref)
            else:
                invalidate(e.target_ref)
                continue
        data[e.ref] = e
        by_key[e.key].append(e.ref)

    visible = tuple(e for ref, e in data.items() if ref not in invalid and e.key not in blocked)
    current_by_key = defaultdict(list)
    for e in visible:
        if e.ref not in superseded:
            current_by_key[e.key].append(e)
    beliefs = tuple(_belief(subject, scope, key, rows, now)
                    for key, rows in sorted(current_by_key.items()))
    return Snapshot(subject, scope, now, beliefs, visible)
