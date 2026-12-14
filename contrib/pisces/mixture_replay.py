"""Evaluate open-loop forecasts separately from closed-loop action costs."""
import json
import random
from statistics import mean

from drift_replay import replay
from prediction import FOUND, MISSING, forecasts


def score(arm, truth):
    history = []
    errors = []
    for index, found in enumerate(truth):
        forecast = forecasts(arm, ["check"], history[:64])["check"]
        errors.append((found - forecast["p_found"])**2)
        history.insert(0, (str(index), FOUND if found else MISSING))
    rows = replay(truth, arm)
    return dict(full_feedback_brier=round(mean(errors), 6),
                cost=sum(row["cost"] for row in rows),
                missed=sum(row["actual"] and not row["check"] for row in rows),
                checks=sum(row["check"] for row in rows))


def experiment():
    cases = dict(absent=[False]*48, return_after_gap=[False]*12+[True]*36,
                 alternating=[True, False]*24, phase_change=[False, True]*12+[False]*24)
    for seed in range(730, 738):
        rng = random.Random(seed)
        cases[f"coin_{seed}"] = [rng.random() < .5 for _ in range(48)]
    return {name: {arm: score(arm, truth) for arm in ("drift", "mixture")}
            for name, truth in cases.items()}


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
