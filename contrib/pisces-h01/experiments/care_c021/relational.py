"""Small evidence-grounded typed rule learner (C02.1 offline diagnostics).

No goal dictionary, domain templates, current target labels, external provider,
or native action authority. ``train`` needs *past* authorized episodes only;
the caller is responsible for this temporal/provenance boundary. ``predict``
has no outcome field. Each goal's sparse conjunctions are evaluated over
currently supplied facts. Contradictory and unsupported conclusions abstain.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from .contracts import Case, Episode, Finding


MAX_FIELDS = 12
MAX_LABEL = 160
MAX_GOALS = 32
MAX_EPISODES = 4096
MAX_SIGNATURES = 512
MAX_ATOMS = 384
MAX_RULES = 4096
MAX_REFS = 1024
MIN_SUPPORT = 3


@dataclass(frozen=True, order=True)
class Atom:
    op: str
    left: str
    right: str

    def holds(self, facts):
        if self.left not in facts:
            return False
        if self.op == "constant":
            return facts[self.left] == self.right
        # Missing operands are unknown, and never satisfy inequality.
        if self.right not in facts:
            return False
        if self.op == "equal":
            return facts[self.left] == facts[self.right]
        if self.op == "different":
            return facts[self.left] != facts[self.right]
        raise ValueError("invalid atom")


@dataclass(frozen=True)
class Rule:
    terms: tuple[Atom, ...]
    outcome: bool
    support: int
    refs: tuple[str, ...]


@dataclass(frozen=True)
class GoalModel:
    goal: str
    rules: tuple[Rule, ...]
    # Same visible fact signature has opposing settled historical outcomes.
    conflicts: frozenset[tuple[tuple[str, str], ...]]
    signatures: int
    positive: int
    negative: int
    atoms: int
    status: str


@dataclass(frozen=True)
class Model:
    scope: str
    goals: tuple[GoalModel, ...]
    admitted_episodes: int


def _label(value):
    return type(value) is str and 0 < len(value) <= MAX_LABEL and bool(value.strip())


def _facts(rows):
    if type(rows) is not tuple or not (0 < len(rows) <= MAX_FIELDS):
        raise ValueError("invalid fact count")
    facts = {}
    for row in rows:
        if type(row) is not tuple or len(row) != 2 or not all(_label(x) for x in row):
            raise ValueError("invalid typed fact")
        key, value = row
        if key in facts:
            raise ValueError("ambiguous duplicate fact key")
        facts[key] = value
    return tuple(sorted(facts.items()))


def _fit(goal, rows):
    # rows: signature -> {bool: representative settled evidence reference}.
    # Repeated concrete configurations contribute at most one support per label.
    signatures = tuple(sorted(rows))
    pos = neg = 0
    conflicts = frozenset(s for s in signatures if len(rows[s]) > 1)
    for i, signature in enumerate(signatures):
        if True in rows[signature]:
            pos |= 1 << i
        if False in rows[signature]:
            neg |= 1 << i

    def result(status, rules=(), atoms=0):
        return GoalModel(goal, tuple(rules), conflicts, len(signatures),
                         pos.bit_count(), neg.bit_count(), atoms, status)

    if len(signatures) > MAX_SIGNATURES:
        return result("capacity_signature")
    if min(pos.bit_count(), neg.bit_count()) < MIN_SUPPORT:
        return result("insufficient_two_sided_support")

    # Truth masks indexed by distinct concrete signatures. These sparse
    # observed atoms can support equality generalization to new object values;
    # constant atoms cannot match unseen values. No domain-specific vocabulary.
    masks = defaultdict(int)
    for i, signature in enumerate(signatures):
        bit = 1 << i
        atoms = [Atom("constant", key, value) for key, value in signature]
        for (k1, v1), (k2, v2) in combinations(signature, 2):
            atoms.append(Atom("equal" if v1 == v2 else "different", k1, k2))
        for atom in atoms:
            masks[atom] |= bit
            if len(masks) > MAX_ATOMS:
                return result("capacity_atoms", atoms=len(masks))

    # A literal incapable of reaching support cannot appear in a useful
    # conjunction. This is monotone filtering, not a ranked shortlist.
    candidates = tuple((a, m) for a, m in sorted(masks.items())
                       if max((m & pos).bit_count(), (m & neg).bit_count()) >= MIN_SUPPORT)
    rules = []
    pure_atoms = {}

    def pure(mask):
        p, n = (mask & pos).bit_count(), (mask & neg).bit_count()
        if p >= MIN_SUPPORT and n == 0:
            return True
        if n >= MIN_SUPPORT and p == 0:
            return False
        return None

    def save(terms, mask, outcome):
        refs = tuple(rows[s][outcome] for i, s in enumerate(signatures) if mask & (1 << i))
        rules.append(Rule(terms, outcome, mask.bit_count(), refs))

    for atom, mask in candidates:
        outcome = pure(mask)
        if outcome is not None:
            pure_atoms[atom] = outcome
            save((atom,), mask, outcome)
    for (a, mask_a), (b, mask_b) in combinations(candidates, 2):
        mask = mask_a & mask_b
        outcome = pure(mask)
        if outcome is None or pure_atoms.get(a) is outcome or pure_atoms.get(b) is outcome:
            # Do not add a redundant specialization of an existing pure literal.
            continue
        save((a, b), mask, outcome)
        if len(rules) > MAX_RULES:
            # Capacity failure cannot silently select a vocabulary-dependent subset.
            return result("capacity_rules", atoms=len(masks))
    return result("fitted" if rules else "no_supported_rule", rules, len(masks))


def train(episodes, scope: str) -> Model:
    if not _label(scope):
        raise ValueError("invalid scope")
    seen = {}
    grouped = defaultdict(lambda: defaultdict(dict))
    for ep in episodes:
        if type(ep) is not Episode:
            raise ValueError("invalid training episode")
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
            # No authorized goal or no actual result. Never vote either class.
            continue
        if ep.goal not in grouped and len(grouped) == MAX_GOALS:
            raise ValueError("goal capacity exceeded")
        votes = grouped[ep.goal][signature]
        old = votes.get(ep.outcome)
        if old is None or ep.ref < old:
            votes[ep.outcome] = ep.ref
    goals = tuple(_fit(goal, rows) for goal, rows in sorted(grouped.items()))
    return Model(scope, goals, len(seen))


def predict(model: Model, case: Case) -> Finding:
    if type(case) is not Case or type(model) is not Model:
        raise ValueError("invalid prediction input")
    if case.scope != model.scope:
        return Finding("unknown", 0., (), "scope_not_admitted")
    if case.goal is None:
        return Finding("unknown", 0., (), "no_explicit_goal")
    if not _label(case.goal):
        raise ValueError("invalid goal")
    signature = _facts(case.facts)
    if (type(case.evidence_refs) is not tuple or len(case.evidence_refs) > MAX_REFS
            or any(not _label(ref) for ref in case.evidence_refs)):
        raise ValueError("invalid current evidence refs")
    if not case.evidence_refs:
        return Finding("unknown", 0., (), "no_current_evidence")
    goal = next((g for g in model.goals if g.goal == case.goal), None)
    if goal is None:
        return Finding("unknown", 0., (), "goal_not_learned")
    if signature in goal.conflicts:
        return Finding("unknown", 0., tuple(dict.fromkeys(case.evidence_refs)),
                       "historical_outcomes_conflict")
    if goal.status != "fitted":
        return Finding("unknown", 0., (), goal.status)
    facts = dict(signature)
    matched = [r for r in goal.rules if all(a.holds(facts) for a in r.terms)]
    if not matched:
        return Finding("unknown", 0., (), "no_supported_rule_matches")
    if len({r.outcome for r in matched}) > 1:
        return Finding("unknown", 0., tuple(dict.fromkeys(case.evidence_refs)),
                       "competing_rules_disagree")
    # No opaque calibrated-probability claim. This monotonically increasing
    # support score prioritizes a finding; duplicate concrete cases do not help.
    # Include only the chosen corroborating rule's source refs, not every match.
    best = min(matched, key=lambda r: (-r.support, len(r.terms), r.terms))
    refs = tuple(dict.fromkeys((*case.evidence_refs, *best.refs)))
    if len(refs) > MAX_REFS:
        return Finding("unknown", 0., (), "evidence_reference_capacity")
    return Finding("obstacle" if best.outcome else "clear",
                   best.support / (best.support + MIN_SUPPORT), refs,
                   f"settled_rule_width_{len(best.terms)}_support_{best.support}")
