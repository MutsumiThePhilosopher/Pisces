"""Versioned synthetic pairs for offline CD experiments."""
from dataclasses import dataclass
from random import Random


SCHEMA = "pisces.cd.synthetic/1"
TARGETS = ("verified_tool_success", "independently_novel_evidence")
DEV_SEEDS = (8123,)
CONFIRM_SEEDS = (27183, 59359, 87431)
HISTORY = 16
EVALUATION = 32
FAMILIES = ("stable", "single_change", "repeated_change", "noise")


@dataclass(frozen=True)
class World:
    id: str
    target: str
    family: str
    # Ground truth is private to this simulator and evaluator.
    histories: tuple[tuple[bool | None, ...], tuple[bool | None, ...]]
    unrelated: tuple[bool | None, ...]
    episodes: tuple[tuple[bool | None, bool | None], ...]
    switches: tuple[int, ...]


def pairs(seeds):
    for seed in seeds:
        for target_number, target in enumerate(TARGETS):
            for index in range(8):
                rng = Random(f"{SCHEMA}:{seed}:{target_number}:{index}")
                family = FAMILIES[index % len(FAMILIES)]
                switches = {
                    "stable": (), "single_change": (8,),
                    "repeated_change": (5, 13, 23), "noise": (),
                }[family]
                strength = rng.uniform(.76, .92) if family != "noise" else .5
                if index >= 4:
                    strength = 1 - strength
                current = strength
                history = [[], []]
                unrelated = []
                episodes = []
                for t in range(-HISTORY, EVALUATION):
                    if t in switches:
                        current = 1 - current
                    observed = rng.random() >= .25
                    draw = rng.random()
                    a = draw < current if observed else None
                    b = draw >= current if observed else None
                    noise = rng.random() < .5 if observed else None
                    if t < 0:
                        history[0].append(a)
                        history[1].append(b)
                        unrelated.append(noise)
                    else:
                        episodes.append((a, b))
                yield World(f"{seed}/{target}/{index}", target, family,
                            (tuple(history[0]), tuple(history[1])), tuple(unrelated),
                            tuple(episodes), switches)
