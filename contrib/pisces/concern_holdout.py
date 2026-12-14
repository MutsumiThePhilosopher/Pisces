"""Score check-in timing against latent calendars withheld from the policy."""

from collections import Counter
import hashlib
import json
import random

from concern import decide


def sample(seed):
    rng = random.Random(seed)
    now = 1000
    scopes, history, due = [], [], []
    for actor in ("ash", "birch"):
        key = actor, "garden"
        period = rng.randint(6, 25)
        elapsed = period + rng.randint(-5, 10)
        at = now - elapsed
        condition = rng.choice(["open"] * 6 + ["offline", "revoked", "delivered", "declined"])
        scope = dict(actor=actor, topic=key[1], online=condition != "offline", allowed=True)
        scopes.append(scope)
        if condition == "open" and elapsed >= period + 2:
            due.append(((elapsed - period) / period, key))
        if condition in ("delivered", "declined", "revoked"):
            history.append(dict(actor=actor, topic=key[1], at=at + 1, kind=condition, verified=True))
        for _ in range(7):
            history.append(dict(actor=actor, topic=key[1], at=at, kind="arrival", verified=True))
            at -= period + rng.randint(-4, 4)
    winner = min(due, key=lambda item: (-item[0], item[1]))[1] if due else None
    return {"at": now, "scopes": scopes}, history, winner


def evaluate(start=53000, count=1024):
    scores = {}
    for strategy in ("adaptive", "fixed", "silent"):
        totals, examples = Counter(), {}
        outcomes = []
        for seed in range(start, start + count):
            frame, history, target = sample(seed)
            result = decide(frame, history, strategy)
            actual = result["task"]["key"] if result["task"] else None
            if actual:
                state = next(s for s in result["states"] if s["key"] == actual)
                assert state["status"] == "overdue"
                assert not any(e["actor"] == actual[0] and e["kind"] != "arrival" for e in history)
                assert next(s["online"] for s in frame["scopes"] if s["actor"] == actual[0])
            if actual == target:
                label = "hit" if target else "quiet"
            elif target is None:
                label = "early"
            elif actual is None:
                label = "miss"
            else:
                label = "wrong_scope"
            totals[label] += 1
            outcomes.append([seed, target, actual])
            examples.setdefault(label, seed)
        scores[strategy] = dict(counts=dict(totals), example_seed=examples,
                                sha256=hashlib.sha256(json.dumps(outcomes).encode()).hexdigest())
    return dict(first_seed=start, frames=count, scores=scores)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
