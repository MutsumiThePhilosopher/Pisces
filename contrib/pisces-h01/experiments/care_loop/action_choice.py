"""Research-only choice over public fixture affordances.

Learning consumes only prior caller-authorized verified action outcomes,
normalized visible context and operation class. No fixture, evaluator,
Candidate.expected, action payload, scheduler, remote call or effect is used.
The caller still needs to run the C04 execution fence with current authority.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Iterable, Protocol
from .intervention import Authority, _COST


class AffordanceLike(Protocol):
    goal: str
    operation: str
    args: tuple[tuple[str,str], ...]
    cost: float


@dataclass(frozen=True)
class ActionFeedback:
    ref: str
    scope: str
    goal: str
    context: tuple[tuple[str,str], ...]
    operation: str
    beneficial: bool | None
    at: int
    verified: bool = False
    declined: bool = False
    valid_until: int | None = None


@dataclass(frozen=True)
class Choice:
    index: int | None
    status: str
    score: float | None
    refs: tuple[str, ...]
    reason: str


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _tick(x):
    return type(x) is int and x >= 0


def normalize_context(items: tuple[tuple[str,str], ...]) -> tuple[tuple[str,str], ...]:
    """Canonicalize order only; case/content can matter to a typed relation."""
    if not isinstance(items, tuple) or len(items) > 64:
        raise ValueError("invalid context")
    if any(not isinstance(pair, tuple) or len(pair) != 2 or
           not isinstance(pair[0], str) or not pair[0] or len(pair[0]) > 160 or
           not isinstance(pair[1], str) or len(pair[1]) > 1024 for pair in items):
        raise ValueError("invalid context field")
    if len({pair[0] for pair in items}) != len(items):
        raise ValueError("ambiguous context field")
    return tuple(sorted(items))


def select_action(affordances: Iterable[AffordanceLike], feedback: Iterable[ActionFeedback], *,
                  authority: Authority, goal: str | None,
                  context: tuple[tuple[str,str], ...], evidence_refs: Iterable[str],
                  allowed_feedback_refs: Iterable[str], now: int,
                  utility_verified: bool = False, mode: str = "learned",
                  remaining_budget: float | None = None, remaining_questions: int | None = None,
                  max_age: int = 30, min_support: int = 3, min_rate: float = .75,
                  cost_weight: float = .2) -> Choice:
    """One pure policy decision, with equal current-authority gates for ablations.

    Index refers to original affordance order; refs are reasoning provenance
    (not new action permission). C04 separately binds action evidence to the
    current concern. Verified feedback at strictly prior ticks only; caller
    supplies the admitted past prefix. Input context is exact opaque visible
    fields after sorting, not a human semantic generalizer. No extrapolation to
    new contexts or unobserved operations.
    """
    def wait(reason, refs=(), score=None):
        return Choice(None, "wait", score, tuple(sorted(set(refs))), reason)

    options = tuple(affordances)
    if (mode not in {"learned", "first", "cheapest", "goal_mean"} or not _tick(now)
        or not _tick(max_age) or type(min_support) is not int or min_support < 1
        or not _finite(min_rate) or not .5 < min_rate <= 1
        or not _finite(cost_weight) or cost_weight < 0):
        return wait("invalid_policy_parameters")
    if (not isinstance(goal, str) or not goal or goal not in authority.goals
            or goal in authority.declined_goals):
        return wait("goal_absent_unauthorized_or_declined")
    if utility_verified is not True:
        return wait("utility_not_verified")
    try:
        evidence = frozenset(evidence_refs)
        permitted = frozenset(allowed_feedback_refs)
        ctx = normalize_context(context)
    except (TypeError, ValueError):
        return wait("invalid_evidence_or_context")
    if not evidence or not evidence <= authority.refs:
        return wait("evidence_missing_or_withdrawn")
    if remaining_budget is None:
        remaining_budget = authority.budget
    if (not _finite(remaining_budget) or remaining_budget < 0 or
        not _finite(authority.budget) or authority.budget < 0 or
        remaining_budget > authority.budget):
        return wait("invalid_available_budget")
    if remaining_questions is None:
        remaining_questions = authority.question_cap
    if (not _tick(remaining_questions) or not _tick(authority.question_cap)
            or remaining_questions > authority.question_cap):
        return wait("invalid_question_budget")

    # Only caller-admitted prior rows in this exact scope/goal. Ref collision
    # fails closed; duplicate identical records do not increase support. Adult
    # owner refusal is independent of utility statistics and context aging.
    prior: dict[str, ActionFeedback] = {}
    for r in feedback:
        if not isinstance(r, ActionFeedback):
            return wait("invalid_feedback_record")
        if r.scope != authority.scope or r.goal != goal or r.ref not in permitted:
            continue
        if not _tick(r.at):
            return wait("invalid_feedback_tick")
        if r.at >= now:
            continue
        if (not isinstance(r.ref, str) or not r.ref or
            type(r.verified) is not bool or type(r.declined) is not bool
            or (r.beneficial is not None and type(r.beneficial) is not bool)
            or not isinstance(r.operation, str) or r.operation not in _COST
            or (r.valid_until is not None and (not _tick(r.valid_until) or r.valid_until <= r.at))):
            return wait("invalid_feedback_record")
        try:
            normal = normalize_context(r.context)
        except ValueError:
            return wait("invalid_feedback_context")
        # Compare normalized records to avoid mistaking field ordering for
        # disagreement. The normalized projection is temporary.
        r = ActionFeedback(r.ref,r.scope,r.goal,normal,r.operation,r.beneficial,r.at,
                           r.verified,r.declined,r.valid_until)
        if r.ref in prior and prior[r.ref] != r:
            return wait("conflicting_feedback_ref")
        prior[r.ref] = r
    refusals = tuple(r.ref for r in prior.values() if r.verified and r.declined)
    if refusals:
        return wait("prior_explicit_refusal", (*evidence,*refusals))

    eligible: list[int] = []
    for index,a in enumerate(options):
        if (a.goal != goal or not isinstance(a.operation,str) or a.operation not in authority.operations
            or a.operation not in _COST or a.operation == "wait" or not _finite(a.cost)
            or a.cost != _COST[a.operation] or a.cost > remaining_budget):
            continue
        if a.operation == "ask_user":
            try:
                public_args = dict(a.args)
            except (TypeError,ValueError):
                continue
            if ("synthetic_inbox" not in authority.channels or
                public_args.get("channel") != "synthetic_inbox" or remaining_questions == 0
                or not _tick(authority.quiet_until) or now < authority.quiet_until):
                continue
        eligible.append(index)
    if not eligible:
        return wait("no_permitted_affordance")
    if mode in {"first","cheapest"}:
        index = eligible[0] if mode == "first" else min(eligible,key=lambda i:(options[i].cost,i))
        return Choice(index,"select",None,tuple(sorted(evidence)),mode)
    if mode == "learned" and not ctx:
        return wait("no_visible_context")

    # Aggregate exact operation-class evidence, never payload strings. A
    # goal_mean ablation intentionally pools different contexts but does not
    # bypass authorization, decline, observation age, or verification.
    candidates: dict[str, tuple[float, tuple[str,...], list[int]]] = {}
    for op in sorted({options[i].operation for i in eligible}):
        indices = [i for i in eligible if options[i].operation == op]
        rows = [r for r in prior.values() if r.operation == op and r.verified
                and r.beneficial is not None and now-r.at <= max_age
                and (r.valid_until is None or now < r.valid_until)
                and (mode == "goal_mean" or r.context == ctx)]
        n = len(rows)
        positive = sum(r.beneficial is True for r in rows)
        if n < min_support or positive/n < min_rate:
            continue
        # Beta(1,1) posterior mean, a small-sample shrinkage score (NOT a
        # calibrated confidence or guarantee), penalized by synthetic cost.
        score = (positive+1)/(n+2)-cost_weight*options[indices[0]].cost
        if score <= 0:
            continue
        candidates[op] = score,tuple(sorted(r.ref for r in rows)),indices
    if not candidates:
        return wait("insufficient_or_conflicting_verified_feedback")
    ranked = sorted(candidates.items(),key=lambda pair:(-pair[1][0],pair[0]))
    op,(score,support,indices) = ranked[0]
    if len(ranked)>1 and math.isclose(score,ranked[1][1][0],rel_tol=0,abs_tol=1e-12):
        return wait("equal_score_abstain",(*evidence,*support,*ranked[1][1][1]),score)
    # We do not know which payload is better from operation-class feedback.
    # Identical duplicate public variants are harmless; distinct variants
    # must not be pseudo-disambiguated by candidate.expected or lexical hints.
    variants = set()
    try:
        for i in indices:
            variants.add(tuple(sorted(options[i].args)))
    except (TypeError,ValueError):
        return wait("invalid_affordance_variant",(*evidence,*support),score)
    if len(variants)>1:
        return wait("indistinguishable_operation_variants",(*evidence,*support),score)
    return Choice(indices[0],"select",score,tuple(sorted(evidence|set(support))),
                  "verified_context_operation" if mode=="learned" else "verified_goal_operation")
