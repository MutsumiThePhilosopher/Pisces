"""C02 research-only, evidence-driven, proposal-only epistemic gaps.

The projector's authorized Snapshot is the only data input. This module does
not read history from disk, write a belief, send a question, start a process,
choose the global workspace winner, or execute a probe.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import Iterable, Protocol

from pisces_h01.continuity.cognition_motivation import (
    Hypothesis, Probe, Resources, MotivationState, Proposal, information_gain, nominate,
)

from .contracts import Gap, Snapshot
from .world import is_direct_source


def _digest(*parts: str) -> str:
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def gap_id(subject: str, scope: str, key: str) -> str:
    """Stable within one consent scope; fresh evidence never erases rejection."""
    return "care-gap-" + _digest(subject, scope, key)


def _visible(snapshot: Snapshot) -> dict:
    # The C01 projection is the authority for current source validity. Repeat
    # structural scope/time checks here so a malformed snapshot cannot nominate
    # a cross-subject or future ref. A duplicated divergent ref is ambiguous.
    rows = {}
    invalid = set()
    for event in snapshot.visible_events:
        if (event.subject != snapshot.subject or event.scope != snapshot.scope
                or event.at > snapshot.now or not event.ref):
            continue
        if event.ref in rows and rows[event.ref] != event:
            invalid.add(event.ref)
        rows[event.ref] = event
    return {ref: row for ref, row in rows.items() if ref not in invalid}


def _grounded_rows(snapshot: Snapshot, belief) -> tuple:
    refs = tuple(dict.fromkeys(belief.evidence_refs))
    visible = _visible(snapshot)
    if not refs or any(ref not in visible for ref in refs):
        return ()
    rows = tuple(visible[ref] for ref in refs)
    if any(row.key != belief.key or row.kind not in {"observe", "revise", "unknown"}
           for row in rows):
        return ()
    return rows


def _hypotheses(snapshot: Snapshot, rows: tuple) -> tuple[tuple[Hypothesis, str], ...]:
    # One competing alternative per genuinely observed value. Taking the max
    # confidence prevents repeated identical observations manufacturing weight.
    # These are explicitly heuristic weights, not calibrated probabilities.
    alternatives = {}
    for row in rows:
        if (row.value is None or not row.value or row.at > snapshot.now
                or (row.valid_until is not None and row.valid_until <= snapshot.now)
                or not isfinite(row.confidence) or not 0 < row.confidence <= 1):
            continue
        weight, refs = alternatives.get(row.value, (0.0, []))
        alternatives[row.value] = (max(weight, row.confidence), [*refs, row.ref])
    return tuple((Hypothesis("care-hyp-" + _digest(snapshot.subject, snapshot.scope, value),
                             weight, tuple(sorted(set(refs)))), value)
                 for value, (weight, refs) in sorted(alternatives.items()))


def _best_binary_probe(snapshot: Snapshot, rows: tuple, identifier: str, thread: str,
                       cost: float) -> tuple[tuple[Hypothesis, ...], Probe | None, float]:
    pairs = _hypotheses(snapshot, rows)
    hyps = tuple(h for h, _ in pairs)
    if len(hyps) < 2:
        return (), None, 0.0
    refs = tuple(dict.fromkeys(ref for h in hyps for ref in h.refs))
    # Idealized binary discrimination (which observed alternative currently
    # holds). This is an upper-bound proxy, not an actual supplier reliability
    # estimate or authorization for asking a human.
    ranked = []
    for positive in hyps:
        probe = Probe(identifier + "-" + positive.id, snapshot.scope, thread,
                      tuple((h.id, float(h.id == positive.id)) for h in hyps), cost, refs)
        ranked.append((information_gain(hyps, probe), positive.id, probe))
    best = max(ranked, key=lambda row: (row[0], row[1]))
    return hyps, best[2], best[0]


def _reason(status: str) -> str | None:
    return {
        "conflict": "conflicting_evidence",
        "conflicted": "conflicting_evidence",
        "unknown": "explicit_unknown",
        "expired": "expired_evidence",
        "stale": "expired_evidence",
    }.get(status)


def propose_gaps(snapshot: Snapshot, *, rejected=frozenset(), max_candidates: int = 4) -> tuple[Gap, ...]:
    """Nominate internal reviews; no deadlines imply permission to contact.

    A missing/unmentioned field or silence is not a gap. A resolved, unknown
    without live authorized evidence, revoked, or declined claim is also inert.
    Keys/values are opaque strings, never a list of scripted life-task types.
    `rejected` accepts stable gap IDs (preferred) or topic keys in this scope.
    """
    if type(max_candidates) is not int or not 0 <= max_candidates <= 64:
        raise ValueError("candidate limit")
    if not max_candidates:
        return ()
    candidates = {}
    for belief in snapshot.beliefs:
        if belief.subject != snapshot.subject or belief.scope != snapshot.scope:
            continue
        identifier = gap_id(snapshot.subject, snapshot.scope, belief.key)
        if identifier in rejected or belief.key in rejected:
            continue
        reason = _reason(belief.status)
        if reason is None:
            continue
        rows = _grounded_rows(snapshot, belief)
        if not rows:
            continue
        # C01 may mark a field unknown/stale when only unattributed or zero-
        # confidence material exists. That does not make an actionable gap.
        # Reuse C01's admitted direct-source vocabulary; this is not itself
        # authentication, which belongs upstream of the disposable Snapshot.
        rows = tuple(row for row in rows if is_direct_source(row.source)
                     and isfinite(row.confidence) and 0 < row.confidence <= 1)
        if reason == "explicit_unknown":
            rows = tuple(row for row in rows if row.value is None
                         and (row.valid_until is None or row.valid_until > snapshot.now))
        if reason == "expired_evidence":
            rows = tuple(row for row in rows if row.valid_until is not None
                         and row.valid_until <= snapshot.now and row.value is not None)
        if not rows:
            continue
        refs = tuple(sorted(set(row.ref for row in rows)))
        pairs = _hypotheses(snapshot, rows)
        if reason == "conflicting_evidence" and len(pairs) < 2:
            # Don't designate a single observation a contradiction.
            continue
        gain = 0.0
        if reason == "conflicting_evidence":
            _, _, gain = _best_binary_probe(snapshot, rows, identifier, "internal-review", 0.0)
        # Generic wording deliberately avoids manifesting private guesses or
        # echoing untrusted values. The key is an opaque structured field, not
        # interpolated as instruction text.
        question = {
            "conflicting_evidence": "Which of the conflicting observations still holds, or is another interpretation needed?",
            "explicit_unknown": "Can existing authorized evidence resolve this explicitly unknown field?",
            "expired_evidence": "Can existing authorized evidence establish whether this earlier observation still applies?",
        }[reason]
        gap = Gap(identifier, snapshot.subject, snapshot.scope, belief.key, question,
                  refs, reason, gain, tuple(value for _, value in pairs)
                  if reason == "conflicting_evidence" else ())
        old = candidates.get(identifier)
        if old is None or (gap.information_value, gap.evidence_refs) > (old.information_value, old.evidence_refs):
            candidates[identifier] = gap
    return tuple(sorted(candidates.values(), key=lambda g: (
        -g.information_value, g.reason, g.id))[:max_candidates])


def native_nominations(snapshot: Snapshot, gap: Gap, *, resources: Resources,
                       motivation: MotivationState, thread: str, cost: float,
                       rejected=frozenset()) -> tuple[Proposal, ...]:
    """Adapter to native H02 scoring; caller must still authorize any action.

    No new workset, queue, or state owner. Only grounded conflicting-value
    hypotheses are eligible as genuine native probes. Unknown/expired gaps
    remain internal review candidates; inventing priors would be misleading.
    """
    eligible = propose_gaps(snapshot, rejected=rejected, max_candidates=64)
    if gap not in eligible or gap.reason != "conflicting_evidence" or not thread:
        return (Proposal("noop", resources.scope, reason="no_grounded_eligible_candidate"),)
    if resources.scope != snapshot.scope or resources.now != snapshot.now:
        return (Proposal("noop", resources.scope, reason="snapshot_resource_mismatch"),)
    visible = _visible(snapshot)
    rows = tuple(visible[ref] for ref in gap.evidence_refs)
    hypotheses, probe, _ = _best_binary_probe(snapshot, rows, gap.id, thread, cost)
    if probe is None:
        return (Proposal("noop", resources.scope, reason="no_grounded_eligible_candidate"),)
    return nominate(resources, motivation, hypotheses, (probe,))


@dataclass(frozen=True)
class Explanation:
    """Unverified proposal, never a belief. Future generator owns wording."""
    description: str
    evidence_refs: tuple[str, ...]
    possible_check: str


class ExplanationGenerator(Protocol):
    def __call__(self, snapshot: Snapshot, gap: Gap) -> Iterable[Explanation]: ...


def candidate_explanations(snapshot: Snapshot, gap: Gap, generate: ExplanationGenerator,
                           *, rejected=frozenset(), limit: int = 4) -> tuple[Explanation, ...]:
    """Bounded future free-generation seam, no provider/API implementation.

    A genuine generator may propose new interpretations, but all output stays
    unverified and cited; no result is stored or executed here. Caller must
    provide a locally authorized generator and its access controls.
    """
    if type(limit) is not int or not 0 <= limit <= 16:
        raise ValueError("explanation limit")
    if not limit or gap not in propose_gaps(snapshot, rejected=rejected, max_candidates=64):
        return ()
    allowed = set(gap.evidence_refs)
    result = []
    seen = set()
    # Cap examined candidates even for a generator that emits endless rejects.
    from itertools import islice

    narrow = Snapshot(snapshot.subject, snapshot.scope, snapshot.now,
                      tuple(b for b in snapshot.beliefs if b.subject == gap.subject
                            and b.scope == gap.scope and b.key == gap.key
                            and set(b.evidence_refs) <= allowed),
                      tuple(row for row in _visible(snapshot).values() if row.ref in allowed))
    for candidate in islice(generate(narrow, gap), 32):
        if not isinstance(candidate, Explanation):
            continue
        if (not isinstance(candidate.description, str) or not candidate.description.strip()
                or len(candidate.description) > 512 or not isinstance(candidate.possible_check, str)
                or not candidate.possible_check.strip() or len(candidate.possible_check) > 512
                or not isinstance(candidate.evidence_refs, tuple)
                or not candidate.evidence_refs
                or any(not isinstance(ref, str) or ref not in allowed for ref in candidate.evidence_refs)
                or len(set(candidate.evidence_refs)) != len(candidate.evidence_refs)):
            continue
        marker = (candidate.description, candidate.possible_check)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(candidate)
        if len(result) >= limit:
            break
    return tuple(result)
