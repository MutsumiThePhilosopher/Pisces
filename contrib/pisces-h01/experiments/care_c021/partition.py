"""C02.2 frozen complementary-partition learner; see PARTITION_PREREG.md.

All minimum-width consistent complete classifiers share authority. A sparse
correlate cannot independently emit a result, missing required input abstains,
and disagreement of equally supported classifiers is preserved. Offline typed
synthetic research, never action authority or natural-language extraction.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json

from .contracts import Case, Episode, Finding
from .relational import (Atom, MAX_ATOMS, MAX_EPISODES, MAX_GOALS, MAX_REFS,
                         MAX_RULES, MAX_SIGNATURES, _facts, _label)

MIN_CELL = 2
MIN_CLASS = 4


@dataclass(frozen=True)
class Cell:
    label: bool | None
    support: int
    refs: tuple[str, ...]


@dataclass(frozen=True)
class Partition:
    atoms: tuple[Atom, ...]
    cells: tuple[Cell, ...]

    def read(self, facts):
        i = sum(1 << j for j, a in enumerate(self.atoms) if a.holds(facts))
        return self.cells[i]


@dataclass(frozen=True)
class GoalModel:
    goal: str
    partitions: tuple[Partition, ...]
    required_fields: tuple[str, ...]
    historical_examples: tuple  # (signature, admitted representative ref)
    conflicts: frozenset
    signatures: int
    fit_count: int
    validation_count: int
    atoms: int
    width: int
    status: str


@dataclass(frozen=True)
class Model:
    scope: str
    goals: tuple[GoalModel, ...]
    admitted_episodes: int


@dataclass(frozen=True)
class Discriminator:
    key: str
    values: tuple[str, str]
    predictions: tuple[str, str]
    evidence_refs: tuple[str, ...]


def _key(scope, goal, facts):
    return sha256(json.dumps((scope, goal, facts), ensure_ascii=True,
                             separators=(",", ":")).encode()).digest()


def _fit(scope, goal, rows):
    signatures = tuple(sorted(rows))
    conflicts = frozenset(s for s in signatures if len(rows[s]) == 2)
    schemas = {tuple(k for k, _ in s) for s in signatures}
    schema = next(iter(schemas)) if len(schemas) == 1 else ()
    samples = tuple((s, min(rows[s].values())) for s in signatures if s not in conflicts)
    fit, val = [], []

    def result(status, partitions=(), atoms=0, width=0):
        return GoalModel(goal, tuple(partitions), schema, samples, conflicts,
                         len(signatures), len(fit), len(val), atoms, width, status)

    if not schema:
        return result("incomplete_training_schema")
    if len(signatures) > MAX_SIGNATURES:
        return result("capacity_signature")
    for label in (False, True):
        group = [(s, label, rows[s][label]) for s in signatures if s not in conflicts and label in rows[s]]
        if len(group) < MIN_CLASS:
            return result("insufficient_split_support")
        ordered = sorted(group, key=lambda row: (_key(scope, goal, row[0]), row[0]))
        k = max(1, len(ordered) // 4)
        val.extend(ordered[:k])
        fit.extend(ordered[k:])

    atoms = set()
    for signature, _, _ in fit:
        atoms.update(Atom("constant", key, value) for key, value in signature)
        # Only equality plus its Boolean complement: no redundant opposite atom.
        atoms.update(Atom("equal", a, b) for a, b in combinations(schema, 2))
        if len(atoms) > MAX_ATOMS:
            return result("capacity_atoms", atoms=len(atoms))
    atoms = tuple(sorted(atoms))
    fit_dicts = tuple(dict(s) for s, _, _ in fit)
    val_dicts = tuple(dict(s) for s, _, _ in val)
    conflict_dicts = tuple(dict(s) for s in sorted(conflicts))

    def mask(atom, ds):
        return sum(1 << i for i, d in enumerate(ds) if atom.holds(d))

    masks = {a: (mask(a, fit_dicts), mask(a, val_dicts), mask(a, conflict_dicts)) for a in atoms}
    full = tuple((1 << len(ds)) - 1 for ds in (fit_dicts, val_dicts, conflict_dicts))
    fpos = sum(1 << i for i, (_, label, _) in enumerate(fit) if label)
    vpos = sum(1 << i for i, (_, label, _) in enumerate(val) if label)
    fneg, vneg = full[0] ^ fpos, full[1] ^ vpos

    def candidate(terms):
        descriptors = []
        for i in range(1 << len(terms)):
            fm, vm, cm = full
            for j, atom in enumerate(terms):
                mf, mv, mc = masks[atom]
                if i & (1 << j):
                    fm, vm, cm = fm & mf, vm & mv, cm & mc
                else:
                    fm, vm, cm = fm & ~mf, vm & ~mv, cm & ~mc
            if not fm:
                if vm:
                    return None  # no supported validation-cell outcome
                descriptors.append((None, fm))
                continue
            if fm.bit_count() < MIN_CELL or ((fm & fpos) and (fm & fneg)):
                return None  # incomplete/pure unsupported fit partition
            label = bool(fm & fpos)
            if vm & (vneg if label else vpos) or (cm and vm):
                return None  # wrong or unresolved validation-cell prediction
            # An inherently conflicting historical observation cannot be given
            # a single label, nor may its partition cell predict unambiguously.
            descriptors.append((None if cm else label, fm))
        cells = tuple(Cell(label, fm.bit_count(), tuple(r[2] for i, r in enumerate(fit) if fm & (1 << i)))
                      for label, fm in descriptors)
        return Partition(terms, cells)

    for width in (1, 2):
        keep = []
        for terms in combinations(atoms, width):
            p = candidate(terms)
            if p is not None:
                keep.append(p)
                if len(keep) > MAX_RULES:
                    return result("capacity_partitions", atoms=len(atoms), width=width)
        if keep:
            return result("fitted", keep, len(atoms), width)
    return result("no_complete_validated_partition", atoms=len(atoms))


def train(episodes, scope: str) -> Model:
    if not _label(scope):
        raise ValueError("invalid scope")
    seen = {}
    grouped = defaultdict(lambda: defaultdict(dict))
    for ep in episodes:
        if type(ep) is not Episode:
            raise ValueError("invalid episode")
        if ep.scope != scope:
            continue
        if not _label(ep.ref) or (ep.goal is not None and not _label(ep.goal)):
            raise ValueError("invalid episode label")
        if ep.outcome is not None and type(ep.outcome) is not bool:
            raise ValueError("invalid settled outcome")
        signature = _facts(ep.facts)
        normalized = (ep.goal, signature, ep.outcome)
        if ep.ref in seen:
            if seen[ep.ref] != normalized:
                raise ValueError("conflicting episode id")
            continue
        seen[ep.ref] = normalized
        if len(seen) > MAX_EPISODES:
            raise ValueError("episode capacity exceeded")
        if ep.goal is None or ep.outcome is None:
            continue
        if ep.goal not in grouped and len(grouped) >= MAX_GOALS:
            raise ValueError("goal capacity exceeded")
        votes = grouped[ep.goal][signature]
        if ep.outcome not in votes or ep.ref < votes[ep.outcome]:
            votes[ep.outcome] = ep.ref
    return Model(scope, tuple(_fit(scope, goal, rows) for goal, rows in sorted(grouped.items())), len(seen))


def _unknown(reason, refs=()):
    return Finding("unknown", 0., tuple(dict.fromkeys(refs)), reason)


def _admit(model, case):
    if type(model) is not Model or type(case) is not Case:
        raise ValueError("invalid prediction input")
    if case.scope != model.scope:
        return None, None, _unknown("scope_not_admitted")
    if case.goal is None:
        return None, None, _unknown("no_explicit_goal")
    if not _label(case.goal):
        raise ValueError("invalid goal")
    if (type(case.evidence_refs) is not tuple or len(case.evidence_refs) > MAX_REFS
            or any(not _label(r) for r in case.evidence_refs)):
        raise ValueError("invalid evidence refs")
    if not case.evidence_refs:
        return None, None, _unknown("no_current_evidence")
    facts = dict(_facts(case.facts)) if case.facts != () else {}
    goal = next((g for g in model.goals if g.goal == case.goal), None)
    if goal is None:
        return None, None, _unknown("goal_not_learned")
    if goal.status != "fitted":
        return None, None, _unknown(goal.status)
    return goal, facts, None


def _predict(goal, facts, refs):
    signature = tuple((k, facts[k]) for k in goal.required_fields)
    if signature in goal.conflicts:
        return _unknown("historical_outcomes_conflict", refs)
    cells = tuple(p.read(facts) for p in goal.partitions)
    labels = {c.label for c in cells}
    if None in labels:
        return _unknown("unresolved_partition_cell", refs)
    if len(labels) != 1:
        return _unknown("validated_partitions_disagree", refs)
    label = next(iter(labels))
    support = min(c.support for c in cells)
    cited = tuple(dict.fromkeys((*refs, *(r for c in cells for r in c.refs))))
    if len(cited) > MAX_REFS:
        return _unknown("evidence_reference_capacity")
    return Finding("obstacle" if label else "clear", support / (support + MIN_CELL), cited,
                   f"validated_partition_width_{goal.width}_support_{support}")


def predict(model: Model, case: Case) -> Finding:
    goal, facts, rejection = _admit(model, case)
    if rejection is not None:
        return rejection
    if not set(goal.required_fields) <= facts.keys():
        return _unknown("missing_required_input", case.evidence_refs)
    return _predict(goal, facts, case.evidence_refs)


def missing_discriminators(model: Model, case: Case) -> tuple[Discriminator, ...]:
    """Bounded, evidence-backed alternatives, not an authorized message action.

    Only replay completions matching every currently observed key, differing in
    a single absent key. A pair must receive opposed *model predictions*, not
    opposed evaluator outcomes. No support for a pair means no suggested query.
    """
    goal, facts, rejection = _admit(model, case)
    if rejection is not None:
        return ()
    missing = tuple(k for k in goal.required_fields if k not in facts)
    if not missing or not facts:
        return ()
    matches = []
    for signature, ref in goal.historical_examples:
        old = dict(signature)
        if any(k not in old or old[k] != v for k, v in facts.items()):
            continue
        result = _predict(goal, old, case.evidence_refs)
        if result.status in ("obstacle", "clear"):
            matches.append((old, ref, result))
    selected = []
    for key in missing:
        # One fixed combination of all *other* missing fields, so this key
        # alone distinguishes a documented pair, not a confounded difference.
        buckets = defaultdict(dict)
        for old, ref, finding in matches:
            rest = tuple((k, old[k]) for k in missing if k != key)
            entries = buckets[rest]
            opposing = entries.get("clear" if finding.status == "obstacle" else "obstacle")
            if opposing is not None and old[key] != opposing[0]:
                val, oldref, oldfinding = opposing
                values, predictions = (val, old[key]), (oldfinding.status, finding.status)
                refs = tuple(dict.fromkeys((*case.evidence_refs, oldref, ref,
                                            *oldfinding.refs, *finding.refs)))
                if len(refs) <= MAX_REFS:
                    selected.append(Discriminator(key, values, predictions, refs))
                    break
            entries[finding.status] = (old[key], ref, finding)
    return tuple(selected)
