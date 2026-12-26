"""Verify retrospective byte and read-count ceilings from actual public-source reads."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
protocol = json.loads((out / "protocol.json").read_text())["cfg"]
catalog = json.loads((out / "inventory.json").read_text())
settlements = json.loads((out / "links.json").read_text())
with gzip.open(out / "executions.jsonl.gz", "rt") as stream:
    executions = {row["key"]: row["result"] for row in map(json.loads, stream)}

quantum = protocol["capacity_quantum"]
capacity = protocol["payload_budget"] // quantum
totals = defaultdict(Counter)
for environment, _, _, arms in settlements:
    events = executions[arms["empty"]]["events"]
    counts = Counter(row[0] for row in events)
    summary = totals[environment]
    summary["trials"] += 1
    summary["empty_bytes"] += sum(row[1] for row in events)
    summary["empty_reads"] += len(events)
    for unit in ("bytes", "reads"):
        best = [0] * (capacity + 1)
        for item in catalog[environment]:
            frequency = counts[item["path"]]
            if not frequency:
                continue
            weight = (item["size"] + quantum - 1) // quantum
            value = frequency * (item["size"] if unit == "bytes" else 1)
            for room in range(capacity, weight - 1, -1):
                best[room] = max(best[room], best[room - weight] + value)
        summary[f"ceiling_{unit}_saved"] += best[capacity]
        for arm in ("correct", "zero_unpriced", "solo"):
            hit_value = sum(row[1] if unit == "bytes" else 1
                            for row in executions[arms[arm]]["events"] if row[3])
            if hit_value > best[capacity]:
                raise ValueError(f"observed {arm} exceeds {unit} ceiling")
            summary[f"{arm}_{unit}_saved"] += hit_value
            if arm == "zero_unpriced":
                summary[f"upper_over_zero_{unit}"] += best[capacity] - hit_value
print(json.dumps(totals, indent=2, sort_keys=True))
