"""Randomized, time-ordered deliveries, hidden until a real block starts."""
from dataclasses import dataclass
from random import Random

from .duplex import Incoming
from .encounters import message, request, sample


CASES = ("changed", "changed", "pending", "withdraw", "different", "duplicate")
ARM = ("serial", "overlap", "interrupt")


@dataclass(frozen=True)
class Scenario:
    initial: tuple
    later: Incoming
    prompt: str
    before: int
    after: int
    kind: str
    layer: int
    order: tuple

    def truth(self):
        return self.after, 7


def scenarios(seed, count, depth, split="test"):
    if depth < 6 or count < 6 or count % 6:
        raise ValueError("incomplete block")
    rng = Random(seed)
    for block in range(count//6):
        indices = list(range(6))
        rng.shuffle(indices)
        for i in indices:
            history = sample(split, rng)
            target = rng.choice(history.group_ids)
            ask = request(split, target, 1, rng.randrange(2 if split == "test" else 1))
            position, latest = history.evidence(ask)
            ids = rng.sample(range(1, 2**44), len(history.messages)+1)
            initial = tuple((Incoming(0, ids[k], event.visible), event.dt)
                            for k, event in enumerate(history.messages))
            kind = CASES[i]
            old = after = latest.day
            if kind in ("changed", "pending"):
                # Both replacements genuinely alter the prior schedule.
                if kind == "pending" and old == 7:
                    old = rng.randrange(7)
                    revised = message(split, target, 1, old, latest.style, latest.dt)
                    initial = tuple((Incoming(0, item.number, revised.visible), dt) if k == position
                                    else (item, dt) for k, (item, dt) in enumerate(initial))
                after = 7 if kind == "pending" else rng.choice([d for d in range(7) if d != old])
                event = message(split, target, 1, after, latest.style, 0)
                arrival = Incoming(0, ids[-1], event.visible)
            elif kind == "different":
                event = sample(split, rng).messages[-1]
                arrival = Incoming(1, ids[-1], event.visible)
            elif kind == "withdraw":
                arrival = Incoming(0, ids[-1], None)
            else:
                arrival = initial[position][0]
            hit = (2, depth//2, depth-4)[(block+i)%3]
            yield Scenario(initial, arrival, ask.text, old, after, kind, hit, tuple(rng.sample(ARM, 3)))
