"""Update cue reliability from one inspected region per trial."""

from collections import defaultdict, deque

import numpy as np


class CueRevision:
    def __init__(self, prior, window=6, *, bounded=False, wake_on_hit=True):
        if type(window) is not int or window < 1:
            raise ValueError("window must be positive")
        self.prior = prior
        self.bounded = bounded
        self.wake_on_hit = wake_on_hit
        self.wake = defaultdict(int)
        self.cooldown = defaultdict(int)
        self.unknown = defaultdict(int)
        self.recent = defaultdict(lambda: deque(maxlen=window))
        self.pending = None
        self.sequence = 0
        self.attempts = defaultdict(lambda: [0, 0])

    def propose(self, regions, cluster):
        """Return a ranked observation or a bounded probe, without claiming a message."""
        if self.pending is not None:
            raise ValueError("settle the previous inspection first")
        if not regions:
            return None
        examples = self.prior.centers.get(cluster, [])
        candidates = []
        for region in regions:
            score = float(np.mean(np.asarray(examples) @ region["descriptor"])) if examples else 0.
            candidates.append((score, region))
        candidates.sort(key=lambda item: item[0], reverse=True)
        distinct = (len(candidates) == 2 and examples and
                    candidates[0][0] - candidates[1][0] > .04)
        self.sequence += 1
        chosen = 0
        estimates = None
        if distinct:
            rows = [self.recent[cluster, arm] for arm in range(2)]
            estimates = [(1 + sum(row)) / (2 + len(row)) for row in rows]
            recovering = self.wake[cluster] > 0
            self.wake[cluster] = max(0, self.wake[cluster] - 1)
            if self.bounded and not recovering and (max(estimates) <= .3 or self.unknown[cluster] >= 3):
                self.cooldown[cluster] = (self.cooldown[cluster] + 1) % 4
                if self.cooldown[cluster]:
                    return None
            else:
                self.cooldown[cluster] = 0
            chosen = int(estimates[1] > estimates[0])
            if (self.bounded and self.unknown[cluster] >= 3) or abs(estimates[0] - estimates[1]) < .2 or estimates[chosen] < .65:
                # Alternate uncertain probes so a neglected option can recover.
                chosen = sum(self.attempts[cluster]) % 2
                mode = "probe"
            else:
                mode = "associated" if chosen == 0 else "alternative"
            self.attempts[cluster][chosen] += 1
        else:
            mode = "unresolved"
            chosen = max(range(len(candidates)), key=lambda i: candidates[i][1]["strength"])
        region = candidates[chosen][1]
        self.pending = (self.sequence, cluster, bool(distinct), chosen)
        return {"ticket": self.sequence, "mode": mode, "region": region,
                "estimated_usefulness": estimates}

    def settle(self, ticket, useful=None, *, verified=False):
        """Feedback concerns only the inspected crop. A miss says nothing about other crops."""
        if type(ticket) is not int or self.pending is None or ticket != self.pending[0]:
            raise ValueError("stale or duplicate inspection")
        if useful is not None and type(useful) is not bool:
            raise ValueError("expected a boolean or unknown")
        _, cluster, distinct, chosen = self.pending
        self.pending = None
        if not distinct:
            return
        if verified is True and useful is not None:
            self.unknown[cluster] = 0
            if self.bounded and self.wake_on_hit and useful:
                self.wake[cluster] = 2
            # Track the outcome of each arm separately; no inferred counterfactual.
            self.recent[cluster, chosen].append(useful)
        else:
            self.unknown[cluster] += 1
