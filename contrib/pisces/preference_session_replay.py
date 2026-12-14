"""Compare one simulated interview across workloads and intervening corrections."""

import json
from pathlib import Path
import random
import tempfile

from preference import ASK_COST, DEFER_COST, WRONG_COST
from preference_session import Interviews


def run(seed, scenario, strategy, root):
    rng = random.Random(seed)
    people = ["cedar", "linden", "elm"]
    rng.shuffle(people)
    uses = dict(zip(people, rng.sample([1, 2, 5], 3)))
    answers = {p: rng.choice(["early", "late"]) for p in people}
    lead = max(uses, key=uses.get)
    path = root/"state.db"
    agent = Interviews(path)
    for p in people:
        agent.update(p, 1, "permit", author=p, verified=True)
    issue = agent.propose(uses, 10, strategy=strategy)
    pending = answers.copy()
    if scenario == "correction":
        answers[lead] = "late" if answers[lead] == "early" else "early"
        agent.update(lead, 2, "declare", author=lead, verified=True, slot=answers[lead])
    if scenario == "withdrawal":
        agent.update(lead, 2, "withdraw", author=lead, verified=True)
        answers.pop(lead)
    agent.db.close()
    agent = Interviews(path)
    accepted = False
    if issue:
        p = issue["person"]
        accepted = agent.receive(issue, 12, author=p, verified=True, status="answered", slot=pending[p])
    suggestions = {p: agent.suggestion(p) for p in people}
    agent.db.close()
    wrong = sum(uses[p] for p in answers if suggestions[p] not in ("hold", answers[p]))
    held = sum(uses[p] for p in answers if suggestions[p] == "hold")
    leaks = sum(suggestions[p] != "hold" for p in people if p not in answers)
    return dict(seed=seed, issued=int(bool(issue)), accepted=int(accepted), wrong=wrong,
                held=held, unauthorized=leaks, cost=ASK_COST*bool(issue)+WRONG_COST*wrong+DEFER_COST*held)


def study():
    results = {}
    for scenario in ("stable", "correction", "withdrawal"):
        results[scenario] = {}
        for strategy in ("never", "first", "value"):
            rows = []
            for seed in range(4150, 4182):
                with tempfile.TemporaryDirectory() as root:
                    rows.append(run(seed, scenario, strategy, Path(root)))
            results[scenario][strategy] = dict(totals={k: sum(r[k] for r in rows) for k in rows[0] if k != "seed"},
                                               trials=rows)
    return results


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
