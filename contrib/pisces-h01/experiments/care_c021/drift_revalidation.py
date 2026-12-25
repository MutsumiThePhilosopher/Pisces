"""C02.4b: old epoch can regain authority only under new prospective evidence."""
from collections import Counter

from .contracts import Finding
from .drift import Lifecycle, _case, _match, _facts, _label
from .partition import predict

OLD_VALIDATIONS_PER_CLASS = 3


class RevalidationLifecycle(Lifecycle):
    """Reuse frozen C02.4 with concurrent suspended old-model verification.

    The old model remains a hypothesis only until independently shown current.
    All readout and new epoch proof gates remain in the parent implementation.
    """
    def __init__(self, scope, goal, seed):
        self.old_streak = {}
        super().__init__(scope, goal, seed, mode="lifecycle")

    def _change(self, phase, receipt, why):
        if phase != self.phase and phase in {"SUSPENDED","ACTIVE"}:
            self.old_streak = {}
        super()._change(phase, receipt, why)

    def _resolve_suspended(self, receipt, signature, candidate_match):
        # Parent computed candidate_match before appending, and old model is
        # still frozen; no function refits self.model while suspended. Treat old
        # prediction as prospective from current facts alone. The newly appended
        # receipt is not in that model.
        old = _match(predict(self.model, _case(receipt)), receipt)
        if old is not True:
            self.old_streak = {}
        else:
            # self.rows includes current receipt last. No previously observed
            # configuration, including a fit row or known revalidation sample,
            # can count twice as new prospective independent evidence.
            seen_prior = any(_facts(r.episode.facts)==signature for r in self.rows[:-1])
            if not seen_prior:
                self.old_streak[signature] = receipt
            counts = Counter(r.episode.outcome for r in self.old_streak.values())
            if min(counts[True],counts[False]) >= OLD_VALIDATIONS_PER_CLASS:
                self.active_refs = tuple(dict.fromkeys((*self.active_refs,
                    *(r.episode.ref for r in self.old_streak.values()))))
                self._change("ACTIVE", receipt, "old_epoch_prequential_revalidated")
                self._clear_candidate()
                self.fresh = []
                self.suspect_comparisons = {}
                return
        super()._resolve_suspended(receipt, signature, candidate_match)


def replay_revalidated(scope, goal, seed, stream, *, allowed_refs=None):
    """Authorized chronological replay; never retain withdrawn validation proof."""
    if allowed_refs is not None:
        if type(allowed_refs) not in (set,frozenset) or not all(_label(ref) for ref in allowed_refs):
            raise ValueError("invalid authority")
        seed = (r for r in seed if r.episode.ref in allowed_refs)
        stream = (r for r in stream if r.episode.ref in allowed_refs)
    obj=RevalidationLifecycle(scope,goal,seed)
    for r in stream:
        obj.observe(r)
    return obj
