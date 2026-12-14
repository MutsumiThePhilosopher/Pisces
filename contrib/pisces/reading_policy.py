"""One read decision at a time, with a finite burst allowance and local feedback.

Visible inputs precede the decision. Feedback contains only the chosen result.
Trial labels, the notification schedule and the unchosen reads stay with the referee.
"""
import math

import numpy as np


def observation(row):
    return np.asarray(row["x"], dtype=np.float32)


def outcome(value):
    if value is None:
        return np.zeros(4, np.float32)
    quality, us = value["quality"], value["cpu_us"]
    return np.asarray([quality, math.log1p(us/10000), quality >= .5, us >= 20000], np.float32)


def benefit(y):
    # Prespecified research prices. Actual CPU and correct content are also
    # measured independently, without relying on this proxy.
    return .65*y[..., 0] + .35*y[..., 2] - .08*y[..., 1] - .20


class Budget:
    """Limited attention. A new opportunity every three seconds, up to three."""
    def __init__(self):
        self.balance = 3.

    def advance(self, elapsed):
        self.balance = min(3., self.balance + elapsed/3.)
        return self.balance >= 1.

    def spend(self, action):
        if action not in (0, 1, 2):
            raise ValueError("no such action")
        if action:
            if self.balance < 1:
                raise ValueError("no read credit")
            self.balance -= 1


class Simple:
    """Comparators use exactly the same crop measurements before a decision."""
    def __init__(self, mode, threshold=0., scale=2):
        self.mode, self.threshold, self.scale = mode, threshold, scale
        self.calls = 0

    def decide(self, x, allowed):
        self.calls += 1
        if self.mode == "first":
            use = True
        elif self.mode == "area":
            use = math.expm1(float(x[0]))*math.expm1(float(x[1])) >= self.threshold
        elif self.mode == "thin":
            use = self.calls % int(self.threshold) == 1
        else:
            raise ValueError("unknown comparator")
        return (self.scale if use and allowed else 0), None

    def feedback(self, action, result):
        pass


def fit_simple(traces):
    """Choose the best single area and scale by measured training utility."""
    best = None
    for threshold in (0, 100, 400, 1600, 3200, 6400, 9600, 12800, 16000, 20000):
        for scale in (1, 2):
            value = 0.
            for trace in traces:
                model = Simple("area", threshold, scale)
                budget = Budget()
                for row in trace:
                    action, _ = model.decide(observation(row), budget.advance(row["dt"]))
                    budget.spend(action)
                    if action:
                        value += float(benefit(outcome(row["outcomes"][action-1])))
            best = max(best or (-math.inf, 0, 0), (value, threshold, scale))
    return best[1:]


def step(model, budget, row):
    permitted = budget.advance(row["dt"])
    action, forecast = model.decide(observation(row), permitted)
    budget.spend(action)
    model.feedback(action, outcome(row["outcomes"][action-1] if action else None))
    return action, forecast


class LocalRegression:
    """A strong simple control. Average the nearest observed outcomes."""
    def __init__(self, traces):
        rows = [row for trace in traces for row in trace]
        x = np.stack([observation(row) for row in rows])
        self.mean, self.scale = x.mean(0), x.std(0).clip(.025)
        self.memory = (x-self.mean)/self.scale
        self.results = np.asarray([[outcome(r) for r in row["outcomes"]] for row in rows])

    def decide(self, x, allowed):
        dist = np.square(self.memory-(x-self.mean)/self.scale).mean(1)
        k = min(15, len(dist))
        prediction = self.results[np.argpartition(dist, k-1)[:k]].mean(0)
        value = benefit(prediction)
        action = int(value.argmax()+1) if allowed and value.max() > 0 else 0
        return action, dict(value=value.tolist(), means=prediction.tolist())

    def feedback(self, action, result):
        pass
