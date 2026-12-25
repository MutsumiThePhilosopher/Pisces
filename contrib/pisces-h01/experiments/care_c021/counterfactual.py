"""C02.3 inquiry-only missing-input distinction; see COUNTERFACTUAL_PREREG.

No candidate is a new fact. Hypothetical completions are compared as queries
of the *same* previously fitted typed model, with identical actual case input
except one missing value. Source/permission checks remain the caller's job.
"""
from dataclasses import dataclass
from itertools import combinations

from .contracts import Case
from .partition import Model, missing_discriminators, predict
from .relational import MAX_REFS


MAX_PATTERNS = 64


@dataclass(frozen=True)
class Inquiry:
    key: str
    values: tuple[str, str]
    predictions: tuple[str, str]
    kind: str  # historical | hypothetical, never observed-current
    evidence_refs: tuple[str, ...]
    value_refs: tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True)
class InquiryResult:
    inquiries: tuple[Inquiry, ...]
    reason: str


def _empty(reason):
    return InquiryResult((), reason)


def _unique(refs):
    return tuple(dict.fromkeys(refs))


def _relation_changes(a, b, compared_values):
    return any((a == x) != (b == x) for x in compared_values)


def _opposite(a, b):
    return {a, b} == {"obstacle", "clear"}


def assess(model: Model, case: Case) -> InquiryResult:
    """Return at most one bounded *potential* inquiry; no action or fact writes."""
    initial = predict(model, case)
    if initial.reason != "missing_required_input":
        return _empty("not_a_supported_missing_input_case")
    goal = next(g for g in model.goals if g.goal == case.goal)
    facts = dict(case.facts)
    missing = tuple(k for k in goal.required_fields if k not in facts)
    if len(missing) != 1:
        return _empty("not_exactly_one_missing_field")
    key = missing[0]

    compared = set()
    constant_values = set()
    for partition in goal.partitions:
        for atom in partition.atoms:
            if atom.op == "equal":
                if atom.left == key and atom.right in facts:
                    compared.add(facts[atom.right])
                if atom.right == key and atom.left in facts:
                    compared.add(facts[atom.left])
            elif atom.op == "constant" and atom.left == key:
                constant_values.add(atom.right)
    if not compared:
        return _empty("no_learned_transferable_comparison")

    # Vocab is a disposable join of the already admitted historical examples;
    # each value keeps a stable observed ref. Present compared values may
    # supply unseen tokens for a relational counterfactual, not proof that they
    # actually occur in the missing field's current domain.
    historical_vocab = {}
    matches = {}
    for signature, ref in goal.historical_examples:
        old = dict(signature)
        value = old[key]
        if value not in historical_vocab or ref < historical_vocab[value]:
            historical_vocab[value] = ref
        if all(k in old and old[k] == v for k, v in facts.items()):
            if value not in matches or ref < matches[value]:
                matches[value] = ref

    def accept(values, predictions, kind, proof, value_refs):
        if not all(value_refs) or not _opposite(*predictions):
            return None
        if not _relation_changes(*values, compared):
            return None
        basis = _unique((*case.evidence_refs, *proof, *value_refs[0], *value_refs[1]))
        if len(basis) > MAX_REFS:
            return None
        return Inquiry(key, values, predictions, kind, basis, value_refs)

    # A successful prior complete observation pair is stronger than a model
    # extrapolation. Neither tier asserts those values currently exist.
    for d in missing_discriminators(model, case):
        if d.key != key or not all(v in matches for v in d.values):
            continue
        inquiry = accept(d.values, d.predictions, "historical", d.evidence_refs,
                         tuple((matches[v],) for v in d.values))
        if inquiry is not None:
            return InquiryResult((inquiry,), "historical_completion_pair")

    values = set(historical_vocab) | compared
    if len(values) < 2:
        return _empty("insufficient_admitted_alternatives")
    predicates = tuple(sorted(compared | constant_values))

    # Equal truth vectors have identical predictions from all selected
    # partitions. Include every class; fail on capacity rather than pruning a
    # lexically selected subset. Prefer a currently cited token within a class.
    representatives = {}
    for value in sorted(values):
        pattern = tuple(value == v for v in predicates)
        prior = representatives.get(pattern)
        if prior is None or (value in compared and prior not in compared):
            representatives[pattern] = value
        if len(representatives) > MAX_PATTERNS:
            return _empty("hypothetical_pattern_capacity")
    predicted = []
    for value in sorted(representatives.values()):
        # SAME actual evidence packet for both alternatives. The assigned value
        # is only a hypothesis in this local calculation, never added to the
        # original Case or to historical observation records.
        hypothetical = Case(case.scope, tuple(sorted((*facts.items(), (key, value)))),
                            case.goal, case.evidence_refs)
        finding = predict(model, hypothetical)
        if finding.status in ("obstacle", "clear"):
            source_refs = _unique((*(case.evidence_refs if value in compared else ()),
                                   *((historical_vocab[value],) if value in historical_vocab else ())))
            predicted.append((value, finding, source_refs))

    for (v1, p1, r1), (v2, p2, r2) in combinations(predicted, 2):
        inquiry = accept((v1, v2), (p1.status, p2.status), "hypothetical",
                         (*p1.refs, *p2.refs), (r1, r2))
        if inquiry is not None:
            return InquiryResult((inquiry,), "hypothetical_distinguishing_pair")
    return _empty("no_opposed_transferable_predictions")


def propose(model: Model, case: Case) -> tuple[Inquiry, ...]:
    return assess(model, case).inquiries
