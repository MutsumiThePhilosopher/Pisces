"""C03 disposable concern replay and native attention adapter (research-only).

The host admits the synthetic journal prefix and supplies current evidence
permissions. Event labels are not authentication. Nothing in this module can
write the journal, send a message, execute a tool, or create a scheduling loop.
"""
from dataclasses import dataclass, replace
from math import isfinite

from pisces_h01.continuity.cognition_attention import select
from .contracts import Concern, ConcernEvent, Opportunity


_KINDS = frozenset(("observe", "activate", "review", "attempt", "feedback",
                    "dormant", "resolve", "reject", "withdraw", "authorize",
                    "interrupt"))
_OUTCOMES = frozenset(("helpful", "unhelpful", "failed", "unknown",
                       "resolved", "declined"))
_MAX_LABEL = 160
_MAX_REFS = 128
_PENALTY_CAP = 8


def _label(value):
    return (type(value) is str and 0 < len(value) <= _MAX_LABEL
            and bool(value.strip()))


def _time(value):
    return type(value) is int and value >= 0


def _unit(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def _authorization(refs):
    if isinstance(refs, (str, bytes)):
        raise ValueError("allowed_refs must be an iterable of references")
    try:
        refs = frozenset(refs)
    except TypeError as exc:
        raise ValueError("invalid authorized references") from exc
    if not all(map(_label, refs)):
        raise ValueError("invalid authorized reference")
    return refs


def _evidence(refs):
    return (type(refs) is tuple and 0 < len(refs) <= _MAX_REFS
            and all(map(_label, refs)) and len(set(refs)) == len(refs))


def _validate_opportunity(o, e):
    if (type(o) is not Opportunity
            or not all(map(_label, (o.id, o.subject, o.scope, o.goal)))
            or o.scope != e.scope
            or not _evidence(o.refs)
            or not _time(o.observed_at) or o.observed_at > e.at
            or not all(map(_unit, (o.value, o.urgency, o.helpability, o.confidence)))):
        raise ValueError("invalid opportunity")


def _validate(e):
    if (not _label(e.ref) or not _time(e.at)
            or type(e.kind) is not str or e.kind not in _KINDS):
        raise ValueError("invalid concern event")
    if e.kind == "observe":
        _validate_opportunity(e.opportunity, e)
        if e.target is not None or e.outcome is not None:
            raise ValueError("observation cannot supply transition")
        return
    if e.opportunity is not None or not _label(e.target):
        raise ValueError("control requires unambiguous concern target")
    if e.kind == "feedback":
        if type(e.outcome) is not str or e.outcome not in _OUTCOMES:
            raise ValueError("invalid verified outcome category")
    elif e.outcome is not None:
        raise ValueError("unexpected outcome")


@dataclass(frozen=True)
class _Record:
    """Private replay accumulator, never persisted or supplied by a model."""
    opportunity: Opportunity
    state: str
    seen_refs: frozenset[str]
    attempts: int = 0
    ineffective: int = 0
    pending: bool = False
    last_review: int | None = None


def _base(o):
    # Only V,T,A,Q are supplied by the contract. Do not invent goal certainty
    # or a clock-driven pending-term. Renormalize the supplied weights.
    return o.confidence * ((.30 * o.value + .20 * o.urgency
                             + .20 * o.helpability) / .70)


def _priority(row):
    if row.state in ("closed", "resolved"):
        return 0.0
    return max(0.0, min(1.0, _base(row.opportunity) / (1 + row.ineffective)))


def _to_concern(row):
    o = row.opportunity
    return Concern(o.id, o.subject, o.scope, o.goal, o.refs, row.state,
                   _priority(row), row.attempts, o.observed_at, row.last_review)


def reduce(events, scope, now, allowed_refs):
    """Replay a caller-admitted stream in one scope to a disposable concern view.

    The stream's owner is responsible for authenticating control/event sources;
    `allowed_refs` is the separate current evidence grant (not event authority).
    Same-ref retransmission is idempotent; divergent IDs, backdating and
    malformed in-scope events fail closed. Foreign scopes are not examined.
    Output is filtered by current evidence, even for closed items. Suppression
    is nevertheless reconstructed from all admitted control events, so deleting
    or changing a concern's visible evidence cannot undo a prior refusal.

    The first opportunity ID is canonical for (scope, subject, goal); aliases
    cannot create multiple votes or bypass owner decline. A timestamp or
    repeated evidence alone cannot increase priority or resurrect a concern.
    """
    if not _label(scope) or not _time(now):
        raise ValueError("invalid projection scope/time")
    allowed = _authorization(allowed_refs)
    records = {}
    aliases = {}
    by_goal = {}
    seen = {}
    cursor = -1

    for e in events:
        if type(e) is not ConcernEvent:
            raise ValueError("invalid concern event type")
        if e.scope != scope:
            continue
        if not _time(e.at):
            raise ValueError("invalid concern event time")
        if e.at > now:
            break
        _validate(e)
        if e.ref in seen:
            if seen[e.ref] != e:
                raise ValueError("conflicting concern event ref")
            continue
        if e.at < cursor:
            raise ValueError("backdated concern event")
        seen[e.ref] = e
        cursor = e.at

        if e.kind == "observe":
            o = e.opportunity
            key = (o.subject, o.goal)
            canonical = by_goal.get(key, o.id)
            old_alias = aliases.get(o.id)
            if old_alias is not None and old_alias != canonical:
                raise ValueError("concern ID reused for different subject or goal")
            if canonical in records:
                prev = records[canonical]
                if (prev.opportunity.subject, prev.opportunity.goal) != key:
                    raise ValueError("concern ID collision")
            by_goal[key] = canonical
            aliases[o.id] = canonical
            o = replace(o, id=canonical)
            prev = records.get(canonical)
            if prev is None:
                # Explicit goal and positive support are needed to nominate.
                state = "open" if _base(o) > 0 and o.helpability > 0 else "dormant"
                records[canonical] = _Record(o, state, frozenset(o.refs))
                continue

            new_refs = frozenset(o.refs) - prev.seen_refs
            if not new_refs:
                continue
            prior_refs = prev.seen_refs | frozenset(o.refs)
            # Closed/refused goals never become active due to
            # an observation. Mark its refs as used so
            # explicit future authorization cannot resurrect pre-authority data.
            if prev.state == "closed":
                records[canonical] = replace(prev, seen_refs=prior_refs)
                continue
            # A later-arriving observation can be about earlier facts; do not
            # allow stale semantic revisions to replace newer concern evidence.
            if (o.observed_at < prev.opportunity.observed_at
                    or (prev.state in ("dormant", "resolved")
                        and prev.last_review is not None
                        and o.observed_at < prev.last_review)):
                records[canonical] = replace(prev, seen_refs=prior_refs)
                continue
            if prev.pending:
                records[canonical] = replace(prev, opportunity=o, seen_refs=prior_refs)
                continue
            state = "open" if _base(o) > 0 and o.helpability > 0 else "dormant"
            if prev.state == "active" and state == "open":
                state = "active"
            records[canonical] = replace(prev, opportunity=o, seen_refs=prior_refs,
                                           state=state)
            continue

        canonical = aliases.get(e.target)
        if canonical is None:
            raise ValueError("unknown concern target")
        prev = records[canonical]
        state = prev.state
        if e.kind in ("reject", "withdraw"):
            # Retain a stable block (scope+subject+goal), even if an action
            # receipt arrives after refusal. It can only constrain future care;
            # it cannot retroactively undo any effect.
            records[canonical] = replace(prev, state="closed", pending=False,
                                           last_review=e.at)
        elif e.kind == "authorize":
            if state != "closed":
                continue
            # Distinct owner permission, but not a new reason for intervention.
            records[canonical] = replace(prev, state="dormant", pending=False,
                                           last_review=e.at)
        elif state == "closed":
            # No event other than explicit owner authorization unblocks it.
            continue
        elif e.kind == "activate":
            if state == "open" and not prev.pending:
                records[canonical] = replace(prev, state="active",
                                               last_review=e.at)
        elif e.kind == "review":
            if state in ("open", "active", "dormant"):
                records[canonical] = replace(prev, last_review=e.at)
        elif e.kind == "attempt":
            if state == "active" and not prev.pending:
                records[canonical] = replace(prev, attempts=prev.attempts + 1,
                                               pending=True, last_review=e.at)
        elif e.kind == "feedback":
            if not prev.pending:
                continue
            penalty = prev.ineffective
            if e.outcome in ("unhelpful", "failed", "unknown"):
                penalty = min(_PENALTY_CAP, penalty + 1)
            elif e.outcome in ("helpful", "resolved"):
                penalty = max(0, penalty - 1)
            state = ("closed" if e.outcome == "declined" else
                     "resolved" if e.outcome == "resolved" else "dormant")
            records[canonical] = replace(prev, state=state, pending=False,
                                           ineffective=penalty, last_review=e.at)
        elif e.kind == "dormant":
            if state in ("open", "active"):
                # Preserve a pending attempt so a later real result can settle.
                records[canonical] = replace(prev, state="dormant",
                                               last_review=e.at)
        elif e.kind == "interrupt":
            if state == "active":
                next_state = "dormant" if prev.pending else "open"
                records[canonical] = replace(prev, state=next_state,
                                               last_review=e.at)
        elif e.kind == "resolve":
            # Trusted explicit synthetic resolution; don't hide an outstanding
            # verification under an unbound retrospective claim.
            if state in ("open", "active", "dormant") and not prev.pending:
                records[canonical] = replace(prev, state="resolved",
                                               last_review=e.at)
    return tuple(_to_concern(row) for row in records.values()
                 if set(row.opportunity.refs) <= allowed)


def nominations(concerns, *, allowed_refs):
    """Project eligible open concerns; active ones await host settlement."""
    allowed = _authorization(allowed_refs)
    cards = []
    ids = set()
    for c in concerns:
        if (type(c) is not Concern
                or not all(map(_label, (c.id, c.subject, c.scope, c.goal)))
                or not _evidence(c.refs)
                or not _unit(c.priority)
                or not _time(c.attempts) or not _time(c.observed_at)
                or type(c.state) is not str
                or c.state not in ("open", "active", "dormant", "resolved", "closed")
                or (c.last_review is not None and not _time(c.last_review))):
            raise ValueError("invalid concern projection")
        if c.id in ids:
            raise ValueError("duplicate concern projection")
        ids.add(c.id)
        if c.state != "open" or c.priority <= 0 or not set(c.refs) <= allowed:
            continue
        cards.append(dict(id="care:" + c.id, kind="care_concern",
                          refs=c.refs, scope=(c.scope,), priority=c.priority,
                          question=c.id, body=dict(concern_id=c.id, goal=c.goal,
                              subject=c.subject, permission="internal_candidate_only")))
    return tuple(cards)


def select_concerns(concerns, *, allowed_refs, other_candidates=(),
                    wait_age=None, lane_age=None, slots=4, bytes_budget=4096,
                    presented=()):
    """Compete in the *existing* pure native selector; not a scheduler.

    Hosts supply native debt from completed usable presentations. No control
    event is emitted here. `care_concern` is an experimental lane name accepted
    by the generic selector, not a registered production codelet.
    """
    allowed = _authorization(allowed_refs)
    return select(wait_age or {}, [*other_candidates,
                                  *nominations(concerns, allowed_refs=allowed)],
                  trusted_refs=allowed, slots=slots, bytes_budget=bytes_budget,
                  lane_age=lane_age, presented=presented)
