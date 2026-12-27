"""Recount actual plans and verified native results from the sealed public rows."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check(root):
    forecasts = rows(root / "forecasts.jsonl.gz")
    outcomes = rows(root / "outcomes.jsonl.gz")
    result = json.loads((root / "verified.json").read_text())
    keys = ("family", "engine", "load", "offset", "seed")
    sizes = defaultdict(lambda: {"pairs": 0, "changed_plan": 0, "changed_success": 0,
                                 "net_success_vs_dense": 0, "net_success_vs_legacy": 0})
    submitted = 0
    for f, o in zip(forecasts, outcomes, strict=True):
        if any(f[k] != o[k] for k in keys):
            raise ValueError("Plans and settlement keys differ")
        p, s = f["plans"], o["outcomes"]
        if p.keys() != s.keys() or any(len(p[k]) != len(s[k]) for k in p):
            raise ValueError("Native outcomes do not cover every sealed plan")
        submitted += sum(map(len, s.values()))
        if f["load"] == 31:
            part = sizes[f'{f["family"]}/{f["engine"]}']
            for main, dense, correct, same, old in zip(p["compact"], p["compact_dense"],
                    s["compact"], s["compact_dense"], s["candidate"], strict=True):
                part["pairs"] += 1
                part["changed_plan"] += main != dense
                part["changed_success"] += correct[0] != same[0]
                part["net_success_vs_dense"] += correct[0] - same[0]
                part["net_success_vs_legacy"] += correct[0] - old[0]
    selected = [v for k, v in sizes.items() if not k.startswith("rebound/")]
    repeat = lambda name: sum(row[name] for row in selected)
    target = {load: {field: sum(p["target_context"][field] for tag, p in result["panels"].items()
                               if tag.endswith(f"/{load}")) for field in ("compact", "legacy", "readable")}
              for load in (31, 32)}
    assert submitted == result["native_checks"] == 80640
    assert len(forecasts) == len(outcomes) == result["closed"] == 360
    assert target == {31: {"compact": 1152, "legacy": 0, "readable": 1152},
                      32: {"compact": 0, "legacy": 0, "readable": 1152}}
    assert (repeat("pairs"), repeat("changed_plan"), repeat("changed_success")) == (768, 12, 6)
    assert all(part["net_success_vs_dense"] == 0 for part in selected)
    assert result["stable_family_joint"] == "FAIL"
    return {"raw_committed_plans": submitted, "sealed_batches": len(forecasts),
            "rated_original_causal": result["rated_causal"], "rated_original_exact": result["rated_noninferior"],
            "rated_cells": result["rated_cells"], "rated_original_frozen": result["rated_frozen"],
            "target_context": target, "load_31_per_panel": dict(sizes), "primary_gate": result["stable_family_joint"]}


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2, sort_keys=True))
