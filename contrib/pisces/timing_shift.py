"""Exhaustive eight-window histories with three independently weighted futures."""

from itertools import product
import json
from math import prod

from timing_replay import replay

MODES = ("hazard", "change-point")
REGIMES = {"stable": ((.15, .15), (.85, .85)),
           "reversal": ((.15, .85), (.85, .15)),
           "independent": ((.5, .5),)}


def summarize(rows, regimes):
    # The current outcome is scored only after all forecasts and decisions are sealed.
    brier = early = wait = mass = 0.
    for row in rows:
        for before, after in regimes:
            chances = [before]*4 + [after]*4
            weight = prod(p if bit == "1" else 1-p for bit, p in zip(row["history"], chances, strict=True))
            weight /= len(regimes)
            probability = row["p_missing"]
            mass += weight
            brier += weight * (after * (1-probability)**2 + (1-after) * probability**2)
            early += weight * (1-after) * (row["check"] == 0)
            wait += weight * after * row["check"]
    assert abs(mass-1) < 1e-10
    return dict(brier=round(brier, 6), premature_per_opportunity=round(early, 6),
                missing_wait_seconds_per_opportunity=round(wait, 6))


def study():
    report = {}
    for mode in MODES:
        rows = []
        for bits in product((0, 1), repeat=8):
            history = tuple(None if bit else 10 for bit in bits)
            missing = replay(mode, history, None)
            delayed = replay(mode, history, 10)
            assert len(missing["checks"]) == 1
            check, = missing["checks"]
            assert delayed["checks"] == ([0] if check == 0 else [])
            first = missing["frames"][0]
            assert first["timing"] == delayed["frames"][0]["timing"]
            assert first["action"] == delayed["frames"][0]["action"]
            rows.append(dict(history="".join(map(str, bits)), p_missing=first["timing"]["p_missing"], check=check))
        report[mode] = dict(scores={name: summarize(rows, mix) for name, mix in REGIMES.items()}, rows=rows)
    return report


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
