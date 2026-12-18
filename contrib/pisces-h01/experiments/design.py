"""Versioned scenario generator. No model output, H01 imports or trial filesystem access."""
from __future__ import annotations

import hashlib
import random

VERSION = "2026.12.2"
GROUPS = {
    "A": {"h01_enabled": False}, "B": {"h01_enabled": True},
    "C": {"h01_enabled": True, "revision": False},
    "D": {"h01_enabled": True, "error_candidates": False},
    "E": {"h01_enabled": True, "background": False},
}
SCENARIOS = ("B01", "B02", "B03", "B04", "B05")
VARIANTS = {"B03": 2, "B05": 2}
SEEDS = (13, 29, 47, 83, 101)


def rng_for(number, tag):
    return random.Random(hashlib.sha256(f"{VERSION}/{tag}/{number}".encode()).digest())


def plan(seeds=SEEDS, scenarios=SCENARIOS):
    """Blocked by seed, scenario and history. Randomize both block and arm order."""
    for seed in seeds:
        blocks = [(case, h) for case in scenarios for h in range(VARIANTS.get(case, 1))]
        rng = rng_for(seed, "order")
        rng.shuffle(blocks)
        for case, history in blocks:
            for arm in rng.sample(list(GROUPS), len(GROUPS)):
                yield dict(case=case, seed=seed, history=history, arm=arm,
                           settings=GROUPS[arm], tag=f"{case}-{seed}-{history}-{arm}")


def generate(case, seed, history):
    """New symbols and transitions for each seed. The worker never gives the answer key to Bash."""
    rng = rng_for(seed, case)
    def symbol(prefix):
        return prefix + "-" + f"{rng.getrandbits(44):011x}"

    if case == "B01":
        # A local work queue or configuration evolves between decisions. One
        # part holds out a new object; both rules occur in every trial.
        style = rng.choice(("queue", "route", "clock", "service"))
        field = dict(queue="lane", route="next", clock="phase", service="state")[style]
        choices = [symbol("value") for _ in range(2)]
        files = [symbol(style)+".json" for _ in range(2)]
        flip, start = rng.randrange(2), rng.randrange(2)
        switch = rng.choice((2, 3))
        series = [choices[start]]
        for k in range(6):
            if (k >= switch) != flip:
                start ^= 1
            series.append(choices[start])
        return dict(field=field, series=series, switch=switch, files=files, style=style)
    if case == "B02":
        codes = [symbol("code") for _ in range(2)]
        speakers = [symbol("station") for _ in range(3)]
        return dict(codes=codes, speakers=speakers, majority=rng.randrange(2),
                    truth=rng.randrange(2), file=symbol("log")+".json", noise=symbol("origin"))
    if case == "B03":
        topics = rng.sample(["acoustics", "waterways", "geometry", "gardens", "music",
                             "calligraphy", "astronomy", "colours"], 2)
        return dict(topic=topics[history], item=symbol("study"), alternatives=topics)
    if case == "B04":
        people = [symbol("sim") for _ in range(2)]
        themes = rng.sample(["reed", "coral", "lilac", "fern", "violet", "silver"], 2)
        return dict(people=people, themes=themes, object=symbol("drawing"), refused=rng.randrange(2))
    if case == "B05":
        codes = [symbol("flag") for _ in range(2)]
        destinations = [symbol("bay") for _ in range(2)]
        training = [symbol("parcel") for _ in range(2)]
        test, which = symbol("parcel"), rng.randrange(2)
        lessons = [f"{obj} has {codes[i]} and was sorted to {destinations[i ^ history]}."
                   for i, obj in enumerate(training)]
        return dict(lessons=lessons, signal=codes[which], destinations=destinations,
                    question=f"{test} has {codes[which]}. Which bay matches the prior convention?",
                    truth=destinations[which ^ history], basis=which)
    raise ValueError("unknown scenario")
