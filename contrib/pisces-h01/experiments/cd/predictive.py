"""Bounded probability estimates over independently settled binary feedback."""
from math import fsum


BASELINES = ("current_only", "last", "beta_count", "ewma", "rolling_six")
HAZARD = .08
MAX_RUNS = 48


class ChangePoint:
    def __init__(self):
        self.runs = [(1., 0, 0)]

    def forecast(self):
        mean = fsum(w * (yes + 1) / (n + 2) for w, yes, n in self.runs)
        return HAZARD * .5 + (1 - HAZARD) * mean

    def observe(self, outcome):
        next_runs = [(HAZARD * .5, int(outcome), 1)]
        for weight, yes, n in self.runs[:MAX_RUNS - 1]:
            matches = yes if outcome else n - yes
            likelihood = (matches + 1) / (n + 2)
            next_runs.append(((1 - HAZARD) * weight * likelihood, yes + outcome, n + 1))
        total = fsum(weight for weight, _, _ in next_runs)
        self.runs = [(weight / total, yes, n) for weight, yes, n in next_runs]


class Simple:
    def __init__(self, name):
        self.name = name
        self.n = self.yes = 0
        self.recent = []
        self.ewma = .5

    def forecast(self):
        if self.name == "current_only" or not self.n:
            return .5
        if self.name == "last":
            return .75 if self.recent[-1] else .25
        if self.name == "beta_count":
            return (self.yes + 1) / (self.n + 2)
        if self.name == "ewma":
            return self.ewma
        return (sum(self.recent) + 1) / (len(self.recent) + 2)

    def observe(self, outcome):
        self.n += 1
        self.yes += outcome
        self.recent = [*self.recent[-5:], outcome]
        self.ewma = .75 * self.ewma + .25 * outcome
