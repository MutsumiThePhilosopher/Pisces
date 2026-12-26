"""Audit shared probe and movement charges from NI-2 budget experiment receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_ni2_probe_cost import geometry, require, rows


SAME_EVIDENCE = {"same_frozen", "same_shuffle", "same_swap", "same_zero", "literal_shared"}
FIXED_PROBES = {"never": 0, "entropy1": 1, "entropy2": 2, "forced_value": 2}


def audit(root):
    totals = Counter()
    worlds = set()
    for forecast, raw in zip(rows(root / "forecasts.jsonl.gz"), rows(root / "worlds.jsonl.gz"), strict=True):
        key = geometry(forecast)
        require(key == geometry(raw) and key not in worlds, "invalid world binding")
        worlds.add(key)
        for view, scored in zip(forecast["sides"], raw["records"], strict=True):
            require(len(view["initial"]) == 2 and set(view["budgets"]) == set(scored["arms"]) == {"8", "9"},
                    "missing initial probes or budget cells")
            used = set()
            traces = scored["traces"]
            for budget, projections in view["budgets"].items():
                require(set(projections) == set(scored["arms"][budget]) == {"117", "223", "347"},
                        "missing projection")
                for projection, arms in projections.items():
                    linked = scored["arms"][budget][projection]
                    require(set(arms) == set(linked), "missing branch receipt")
                    for arm, planned in arms.items():
                        probes = planned["probes"]
                        probe_count = len(probes)
                        if arm in FIXED_PROBES:
                            require(probe_count == FIXED_PROBES[arm], "forced acquisition count changed")
                        if arm in SAME_EVIDENCE:
                            require(planned["probes"] == arms["adaptive"]["probes"], "same evidence changed")
                            totals["same_evidence_checks"] += 1
                        charged = 2 + probe_count
                        remaining = int(budget) - charged
                        require(probe_count <= 2 and remaining == planned["remaining"], "invalid probe charge")
                        receipt_id = linked[arm]
                        require(type(receipt_id) is int and 0 <= receipt_id < len(traces), "trace ref out of range")
                        used.add(receipt_id)
                        movement = traces[receipt_id]
                        require(movement["policy"] == planned["policy"] and 1 <= len(movement["trace"]) <= remaining,
                                "movement exceeded the registered budget")
                        totals["logical_routes"] += 1
                        totals["charged_probes"] += charged
            require(used == set(range(len(traces))), "unreferenced native trajectory")
            totals["episodes"] += len(traces)
            totals["movements"] += sum(len(item["trace"]) for item in traces)
    require(worlds == {(f, h, i) for f in range(2) for h in (7, 8) for i in range(104)}, "incomplete world grid")
    totals["world_pairs"] = len(worlds)
    official = json.loads((root / "verified.json").read_text())
    require(all(totals[field] == official[field] for field in ("world_pairs", "charged_probes", "episodes", "movements")),
            "aggregate resource totals changed")
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.result), indent=2, sort_keys=True))
