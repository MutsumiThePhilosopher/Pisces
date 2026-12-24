"""Research-only prequential belief lifecycle using unchanged partition learner.

Receipts are *settled past observed outcomes*, not future truths. Rebuild from
ordered authorized receipts after withdrawal. No source authority, action,
scheduler, clock, API, or external I/O is implemented here.
"""
from collections import Counter
from dataclasses import dataclass, replace

from .contracts import Case, Episode, Finding
from .partition import predict, train
from .relational import MAX_EPISODES, MAX_REFS, _facts, _label


WINDOW = 24
MIN_FRESH = 12
MIN_CLASS = 4
VALIDATION_PER_CLASS = 2
SUSPECT_COMPARE = 4


@dataclass(frozen=True)
class Receipt:
    ordinal: int
    episode: Episode


def _recent(rows, limit=WINDOW):
    """Chronological suffix covering at most limit distinct fact configurations."""
    signatures = set()
    selected = []
    for row in reversed(rows):
        signature = _facts(row.episode.facts)
        if signature not in signatures and len(signatures) >= limit:
            break
        signatures.add(signature)
        selected.append(row)
    return tuple(reversed(selected))


def _fit(rows, scope):
    return train((r.episode for r in rows), scope)


def _fitted(model, goal):
    return any(g.goal == goal and g.status == "fitted" for g in model.goals)


def _case(receipt):
    ep = receipt.episode
    return Case(ep.scope, ep.facts, ep.goal, (ep.ref,))


def _match(finding, receipt):
    if finding.status not in {"clear", "obstacle"}:
        return None
    return (finding.status == "obstacle") == receipt.episode.outcome


class Lifecycle:
    """One explicit scope+goal, chronological evidence only.

    Modes frozen/all_history/rolling are matched baseline learners. lifecycle
    freezes an epoch, temporarily abstains after contradiction, corroborates,
    and validates a replacement on later actual receipts.
    """

    def __init__(self, scope: str, goal: str, seed, *, mode="lifecycle"):
        if not _label(scope) or not _label(goal) or mode not in {
            "lifecycle", "frozen", "all_history", "rolling"
        }:
            raise ValueError("invalid lifecycle scope/goal/mode")
        self.scope = scope
        self.goal = goal
        self.mode = mode
        self.seen = {}
        self.cursor = -1
        self.rows = []
        self.transitions = []
        self.epoch = 0
        self.suspect_comparisons = {}
        self.fresh = []
        self.candidate_model = None
        self.candidate_rows = ()
        self.candidate_validations = {}
        self.active_refs = ()
        for receipt in seed:
            if self._admit(receipt) and receipt.episode.outcome is not None:
                self.rows.append(receipt)
        initial = _recent(self.rows) if mode == "rolling" else tuple(self.rows)
        self.model = _fit(initial, scope)
        self.active_refs = tuple(r.episode.ref for r in initial)
        self.phase = "ACTIVE"
        if mode == "lifecycle" and not _fitted(self.model, goal):
            self.phase = "SUSPENDED"
            self.fresh = list(self.rows)

    def _admit(self, receipt):
        if type(receipt) is not Receipt or type(receipt.episode) is not Episode:
            raise ValueError("invalid receipt")
        ep = receipt.episode
        if ep.scope != self.scope or ep.goal != self.goal:
            return False
        if (not _label(ep.ref) or type(receipt.ordinal) is not int or receipt.ordinal < 0
                or (ep.outcome is not None and type(ep.outcome) is not bool)):
            raise ValueError("invalid receipt fields")
        signature = _facts(ep.facts)
        normalized = (signature, ep.outcome)
        if ep.ref in self.seen:
            if self.seen[ep.ref] != normalized:
                raise ValueError("conflicting receipt")
            # Retransmission at a new arrival time has no vote/temporal weight.
            return False
        if receipt.ordinal <= self.cursor:
            raise ValueError("nonmonotone receipt order")
        if len(self.seen) >= MAX_EPISODES:
            raise ValueError("receipt capacity exceeded")
        self.seen[ep.ref] = normalized
        self.cursor = receipt.ordinal
        return True

    def _change(self, phase, receipt, why):
        if phase != self.phase:
            self.transitions.append((receipt.ordinal, self.phase, phase, why))
            self.phase = phase

    def predict(self, case):
        if case.scope != self.scope or case.goal != self.goal:
            return Finding("unknown", 0., (), "scope_or_goal_not_admitted")
        if self.mode == "lifecycle" and self.phase != "ACTIVE":
            # No stale conclusion while resolving a genuinely observed conflict.
            return Finding("unknown", 0., case.evidence_refs, "belief_" + self.phase.casefold())
        finding = predict(self.model, case)
        if self.mode == "lifecycle" and finding.status in {"obstacle", "clear"}:
            # Epoch acceptance depends on the full fit/validation evidence,
            # not only the partition cell's selected supports.
            refs = tuple(dict.fromkeys((*finding.refs, *self.active_refs)))
            if len(refs) > MAX_REFS:
                return Finding("unknown", 0., (), "epoch_evidence_capacity")
            return replace(finding, refs=refs)
        return finding

    def _clear_candidate(self):
        self.candidate_model = None
        self.candidate_rows = ()
        self.candidate_validations = {}

    def _try_candidate(self):
        fresh = _recent(self.fresh)
        labels = {False: set(), True: set()}
        for receipt in fresh:
            labels[receipt.episode.outcome].add(_facts(receipt.episode.facts))
        if (len(labels[False] | labels[True]) < MIN_FRESH
                or min(map(len, labels.values())) < MIN_CLASS):
            return
        model = _fit(fresh, self.scope)
        if _fitted(model, self.goal):
            self.candidate_model = model
            self.candidate_rows = fresh
            self.candidate_validations = {}

    def _resolve_suspended(self, receipt, signature, candidate_match):
        if self.candidate_model is not None:
            if candidate_match is not True:
                self._clear_candidate()
            else:
                fit = {_facts(r.episode.facts) for r in self.candidate_rows}
                if signature not in fit:
                    self.candidate_validations.setdefault(signature, receipt)
                counts = Counter(r.episode.outcome for r in self.candidate_validations.values())
                if min(counts[False], counts[True]) >= VALIDATION_PER_CLASS:
                    self.model = self.candidate_model
                    self.active_refs = tuple(r.episode.ref for r in (
                        *self.candidate_rows, *self.candidate_validations.values()))
                    self.epoch += 1
                    self._change("ACTIVE", receipt, "fresh_epoch_prequential_validated")
                    self._clear_candidate()
                    self.fresh = []
                    self.suspect_comparisons = {}
                    return
        if self.candidate_model is None:
            self._try_candidate()

    def observe(self, receipt):
        """Admit a new receipt *after* prediction; None never updates belief."""
        if not self._admit(receipt):
            return False
        ep = receipt.episode
        if ep.outcome is None:
            return True

        # Compute mismatch against the old epoch and prospective candidate
        # before this receipt enters either fitting data set.
        signature = _facts(ep.facts)
        old = _match(predict(self.model, _case(receipt)), receipt)
        candidate_match = (_match(predict(self.candidate_model, _case(receipt)), receipt)
                           if self.candidate_model is not None else None)
        self.rows.append(receipt)

        if self.mode == "frozen":
            return True
        if self.mode in {"all_history", "rolling"}:
            rows = self.rows if self.mode == "all_history" else _recent(self.rows)
            self.model = _fit(rows, self.scope)
            return True
        if self.phase == "ACTIVE":
            if old is False:
                self.suspect_comparisons = {signature: False}
                self.fresh = [receipt]
                self._change("SUSPECT", receipt, "first_settled_contradiction")
            return True
        self.fresh.append(receipt)
        if self.phase == "SUSPECT":
            if old is not None and signature not in self.suspect_comparisons:
                self.suspect_comparisons[signature] = old
            values = tuple(self.suspect_comparisons.values())
            if values.count(False) >= 2:
                self._change("SUSPENDED", receipt, "distinct_contradiction_corroborated")
                self._try_candidate()
            elif values.count(True) >= 2 or len(values) >= SUSPECT_COMPARE:
                self.suspect_comparisons = {}
                self.fresh = []
                self._change("ACTIVE", receipt, "old_epoch_corroborated")
            return True
        self._resolve_suspended(receipt, signature, candidate_match)
        return True


def replay(scope, goal, seed, stream, *, mode="lifecycle", allowed_refs=None):
    """Rebuild from ordered *currently admitted* receipts after revocation."""
    if allowed_refs is not None:
        if type(allowed_refs) not in (set, frozenset) or not all(_label(ref) for ref in allowed_refs):
            raise ValueError("invalid allowed receipt view")
        seed = (row for row in seed if row.episode.ref in allowed_refs)
        stream = (row for row in stream if row.episode.ref in allowed_refs)
    state = Lifecycle(scope, goal, seed, mode=mode)
    for receipt in stream:
        state.observe(receipt)
    return state
