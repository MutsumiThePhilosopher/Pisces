"""Independently count one warm read plus the three real foreground readers."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("result", type=Path)
root = args.parse_args().result
with gzip.open(root / "executions.jsonl.gz", "rt") as stream:
    results = {item["key"]: item["result"] for item in map(json.loads, stream)}

costs = {}
for key, wave in results.items():
    if len(wave["children"]) != 3:
        raise ValueError(f"expected three separate readers in {key}")
    foreground = Counter()
    for child in wave["children"]:
        for _, size, _, hit in child["events"]:
            if not hit:
                foreground["bytes"] += size
                foreground["count"] += 1
    warm = Counter(bytes=sum(entry[1] for entry in wave["prewarm"]), count=len(wave["prewarm"]))
    costs[key] = foreground, warm

totals = defaultdict(Counter)
for world, _, _, compared in json.loads((root / "links.json").read_text()):
    empty, unwarmed = costs[compared["empty"]]
    if any(unwarmed.values()):
        raise ValueError("empty control has read-ahead")
    foreground, warm = costs[compared["correct"]]
    values = totals[world]
    values["paired_windows"] += 1
    for unit in ("bytes", "count"):
        values[f"empty_{unit}"] += empty[unit]
        values[f"physical_preheat_{unit}"] += warm[unit]
        values[f"foreground_{unit}"] += foreground[unit]
        values[f"combined_{unit}"] += warm[unit] + foreground[unit]

for values in totals.values():
    for unit in ("bytes", "count"):
        values[f"combined_{unit}_saved_percentage"] = (
            100.0 * (1.0 - values[f"combined_{unit}"] / values[f"empty_{unit}"])
        )
print(json.dumps(totals, sort_keys=True, indent=2))
