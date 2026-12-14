"""Rank fictional questions before the scorer draws the next workload."""

from contextlib import closing
import json
from pathlib import Path
import random
import tempfile

from preference import ASK_COST, DEFER_COST
from preference_session import Interviews


def trial(seed, scenario, policy):
    rng = random.Random(seed)
    people = ["cedar", "elm", "linden"]
    rng.shuffle(people)
    # Exactly the same past for a persistent shift and a transient burst.
    high, low = [6, 1, 2], [1, 6, 2]
    past = [high, high, low]
    if scenario == "stable":
        past = [high]*3
    if scenario == "quiet":
        past = [[0]*3, [0]*3, [1, 0, 0]]
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/"session.db"
        agent = Interviews(path)
        with closing(agent.db):
            for person in people:
                agent.update(person, 1, "permit", author=person, verified=True)
            for i, rates in enumerate(past):
                for person, rate in zip(people, rates):
                    for tick in range(rate):
                        if not agent.defer(person, 1, f"work-{i}-{tick}", i*60+tick+1):
                            raise RuntimeError('missing deferral')
        agent = Interviews(path)
        with closing(agent.db):
            if policy in ("recent", "average"):
                issue = agent.propose_from_history(180, recent=policy == "recent")
            else:
                issue = agent.propose({p: 1 for p in sorted(people)}, 180, strategy=policy)
        # The future workload, choices and correction are held by the scorer.
        rates = low if scenario in ("shift", "correction") else high
        if scenario == "quiet":
            rates = [0, 0, 0]
        uses = {p: sum(rng.random() < rate/10 for _ in range(10)) for p,rate in zip(people,rates)}
        agent = Interviews(path)
        with closing(agent.db):
            if scenario == "correction":
                agent.update(people[1], 2, "declare", author=people[1], verified=True, slot="late")
            accepted = False
            if issue:
                accepted = agent.receive(issue, 182, author=issue["person"], verified=True,
                                         status="answered", slot="early")
            if scenario == "correction":
                assert agent.suggestion(people[1]) == "late"
            held = sum(n for p,n in uses.items() if agent.suggestion(p) == "hold")
            return dict(seed=seed, selected=people.index(issue["person"]) if issue else None,
                        asked=int(bool(issue)), accepted=int(accepted), held=held,
                        cost=held*DEFER_COST + bool(issue)*ASK_COST)


def study():
    result = {}
    for scenario in ("stable", "shift", "burst", "quiet", "correction"):
        result[scenario] = {}
        for policy in ("never", "first", "average", "recent"):
            rows = [trial(seed, scenario, policy) for seed in range(4300,4332)]
            totals = {k: sum(r[k] for r in rows) for k in ("asked","accepted","held","cost")}
            result[scenario][policy] = dict(totals=totals, trials=rows)
    return result


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
