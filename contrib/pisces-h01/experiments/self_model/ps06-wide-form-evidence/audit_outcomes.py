"""Count native form outcomes from raw paired rows using only the standard library."""
from collections import defaultdict
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import sys

ARMS = ("zero", "four", "eight", "unfolded", "swap", "clear", "exact")
IDENTITY = ("family", "engine", "index", "side", "seed")


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as records:
        yield from map(json.loads, records)


def audit(directory):
    forecasts = read_rows(directory / "forecasts.jsonl.gz")
    outcomes = read_rows(directory / "outcomes.jsonl.gz")
    by_panel = defaultdict(lambda: {
        "cases": 0, "equal_masks": 0, "outcomes": dict.fromkeys(ARMS, 0),
    })
    cases = set()
    for forecast, outcome in zip_longest(forecasts, outcomes):
        assert forecast is not None and outcome is not None
        key = tuple(forecast[field] for field in IDENTITY)
        assert key == tuple(outcome[field] for field in IDENTITY)
        assert key not in cases
        cases.add(key)
        assert set(forecast["plans"]) == set(outcome["acted"]) == {"ask", "idle"}
        for mode in ("ask", "idle"):
            panel = "/".join((*key[:2], mode))
            for plans, actions in zip(forecast["plans"][mode], outcome["acted"][mode], strict=True):
                summary = by_panel[panel]
                summary["cases"] += 1
                summary["equal_masks"] += plans["eight"][0] == plans["unfolded"][0]
                for arm in ARMS:
                    summary["outcomes"][arm] += actions[arm][0]

    verified = json.loads((directory / "verified.json").read_text())
    assert set(by_panel) == set(verified["panels"]) and len(cases) == verified["world_seed_rows"]
    for name, summary in by_panel.items():
        assert summary["equal_masks"] == summary["cases"]
        frozen = verified["panels"][name]["means"]
        for arm, hits in summary["outcomes"].items():
            assert abs(hits / summary["cases"] - frozen[arm]["success"]) < 1e-12

    print(json.dumps(dict(world_seed_rows=len(cases), panels=by_panel), indent=2, sort_keys=True))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
