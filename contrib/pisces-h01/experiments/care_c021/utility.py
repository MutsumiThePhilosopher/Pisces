"""Isolated C02.1 uncertainty/utility gate; never emits or schedules an action.

There is no semantic/domain vocabulary here and no second fact ledger. The
caller admits current-scope prior feedback from the authoritative journal; this
module reduces that finite view, then returns a proposal-only decision. In
particular, a gap/obstacle is evidence of uncertainty, not evidence that asking
will be helpful. A decline is a veto, not a negative reward to be averaged.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from .contracts import Case, Finding


@dataclass(frozen=True)
class Feedback:
    ref: str
    scope: str
    goal: str
    context: tuple[tuple[str, str], ...]
    beneficial: bool | None
    declined: bool = False


@dataclass(frozen=True)
class UtilityModel:
    """Disposable, immutable reduction; do not persist this alongside Journal."""
    rows: tuple[Feedback, ...]


@dataclass(frozen=True)
class Decision:
    action: str  # observe, ask_candidate, wait; internal only
    confidence: float
    refs: tuple[str, ...]
    reason: str


def _label(x) -> bool:
    return type(x) is str and bool(x.strip()) and len(x) <= 4096


def _context(facts: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    """Opaque exact-context matching; never invent a semantic category."""
    if type(facts) is not tuple or len(facts) > 128:
        raise ValueError("invalid context")
    result = {}
    for item in facts:
        if type(item) is not tuple or len(item) != 2:
            raise ValueError("invalid context row")
        key, value = item
        if not _label(key) or type(value) is not str or len(value) > 4096:
            raise ValueError("invalid context label")
        if key in result and result[key] != value:
            raise ValueError("conflicting context values")
        result[key] = value
    return tuple(sorted(result.items()))


def _refs(*groups: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ref for group in groups for ref in group))


def train_feedback(feedback: Iterable[Feedback]) -> UtilityModel:
    """Use only actually observed, admitted historical feedback.

    Exact duplicate receipt refs are idempotent. Conflicting IDs are invalid
    instead of being counted twice. No outcome is guessed for None, and no
    decoder accesses an external truth source. Revocation is handled by the
    authoritative input filter: reconstruct the model from the new allowed
    receipts; this module cannot erase the source journal or authenticate labels.
    """
    rows = {}
    # Keep this research helper resource-bounded; caller decides what bounded,
    # provenance-complete window is permissible. Fail loudly, never silently
    # truncate away a refusal.
    for n, item in enumerate(feedback):
        if n >= 100_000:
            raise ValueError("feedback view too large")
        if (type(item) is not Feedback or not _label(item.ref) or not _label(item.scope)
                or not _label(item.goal) or type(item.declined) is not bool
                or not (item.beneficial is None or type(item.beneficial) is bool)):
            raise ValueError("invalid feedback")
        normalized = Feedback(item.ref, item.scope, item.goal, _context(item.context),
                              item.beneficial, item.declined)
        if item.ref in rows and rows[item.ref] != normalized:
            raise ValueError("conflicting feedback reference")
        rows[item.ref] = normalized
    return UtilityModel(tuple(rows[ref] for ref in sorted(rows)))


def assess(case: Case, finding: Finding, model: UtilityModel, *, mode: str = "context",
           min_support: int = 2, allowed_refs: frozenset[str] | set[str] | None = None) -> Decision:
    """Return cautious internal decision, not permission to contact someone.

    `goal_mean` deliberately discards context as the strong/simple ablation.
    `context` requires exact normalized observed context; it does not fit
    labels, similarity thresholds or context partitions to the evaluation set.
    An explicit current authority allowset permits historical supporting refs from
    a relational Finding, without relabeling them as current case observations.
    With no allowset, legacy finding checks remain current-only and supplied
    historical feedback is presumed already filtered.
    Both use the same observation count and unanimity gates. No extrapolation
    from a goal with a mixed or sparse history. Confidence is a bounded,
    uncalibrated evidence-strength proxy, not P(user benefit).
    """
    if mode not in {"context", "goal_mean"} or type(min_support) is not int or not 2 <= min_support <= 1000:
        raise ValueError("invalid utility configuration")
    if type(case) is not Case or type(finding) is not Finding or type(model) is not UtilityModel:
        raise ValueError("invalid research record")
    if (not _label(case.scope) or (case.goal is not None and not _label(case.goal))
            or type(case.evidence_refs) is not tuple or type(finding.refs) is not tuple
            or not all(_label(ref) for ref in (*case.evidence_refs, *finding.refs))
            or finding.status not in {"obstacle", "clear", "unknown"}
            or type(finding.score) not in (float, int)
            or not isfinite(finding.score) or not 0 <= finding.score <= 1):
        return Decision("wait", 0.0, (), "invalid_evidence")
    try:
        context = _context(case.facts)
    except ValueError:
        return Decision("wait", 0.0, (), "ambiguous_context")
    # A Finding must have actual present evidence. It can include historical
    # training receipts, but they must be independently admitted at this stage.
    current = set(case.evidence_refs)
    support = set(finding.refs)
    if allowed_refs is None:
        if not support or not support <= current:
            return Decision("wait", 0.0, (), "missing_current_evidence")
    else:
        if (type(allowed_refs) not in (frozenset, set)
                or not all(_label(ref) for ref in allowed_refs)):
            return Decision("wait", 0.0, (), "invalid_authority_view")
        # Check all current refs: filtering one away would leave Case.facts
        # derived from revoked material. Never substitute a historical ref for
        # a current observation in order to bypass this gate.
        if not current & support or not current <= allowed_refs or not support <= allowed_refs:
            return Decision("wait", 0.0, (), "missing_current_or_authorized_support")
    refs = _refs(finding.refs)
    if case.goal is None:
        return Decision("wait", 0.0, refs, "no_explicit_goal")

    # Scope + explicitly expressed goal. No inferred goal or cross-person
    # transfers. Veto applies across all contexts until authoritative owner
    # permission renewal (not implemented/assumed in this experiment).
    relevant = tuple(row for row in model.rows if row.scope == case.scope and row.goal == case.goal
                     and (allowed_refs is None or row.ref in allowed_refs))
    declines = tuple(row.ref for row in relevant if row.declined)
    if declines:
        return Decision("wait", 1.0, _refs(refs, declines), "explicit_goal_refusal")

    if finding.status == "clear":
        return Decision("wait", finding.score, refs, "no_observed_obstacle")
    if finding.status != "obstacle":
        # Observe = examine existing authorized observations/ask nothing.
        # This is not a permission grant to acquire other data.
        return Decision("observe", 0.0, refs, "obstacle_uncertain")

    if mode == "context":
        relevant = tuple(row for row in relevant if row.context == context)
    known = tuple(row for row in relevant if row.beneficial is not None)
    all_refs = _refs(refs, (row.ref for row in relevant))
    if len(known) < min_support or len(known) * 2 < len(relevant):
        return Decision("observe", 0.0, all_refs, "benefit_unobserved_or_sparse")

    # Do not overstate empirical proportions as probabilities. Even consistent
    # past observations have finite uncertainty. Mixed feedback may represent
    # genuinely hidden context or state; no choice of unsupported latent label.
    rate = sum(row.beneficial is True for row in known) / len(known)
    strength = min(float(finding.score), len(known) / (len(relevant) + 2))
    if rate == 1.0 and strength > 0:
        return Decision("ask_candidate", strength, all_refs, "positive_prior_benefit_uncertain")
    if rate == 0.0 and strength > 0:
        return Decision("wait", strength, all_refs, "negative_prior_benefit_uncertain")
    return Decision("observe", 0.0, all_refs, "mixed_feedback_or_weak_obstacle")
