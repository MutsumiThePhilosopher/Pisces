"""Compare closed five-minute cycles in the planned restart cohort."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

from soak_effects import report, require

ENDS = range(30, 2131, 300)


def validate(rows):
    require(len(rows) == 72, "missing sample")
    prior = []
    for i, row in enumerate(rows):
        for field in ("wall_seconds", "sampled_process_cpu_seconds", "rss_bytes", "receipts"):
            value = row[field]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid counter")
        require(0 <= row["wall_seconds"]-30*i < 5, "sample drift")
        end = datetime.fromisoformat(row["last_sample_utc"])
        if i:
            previous = rows[i-1]
            require(previous["receipts"] <= row["receipts"], "receipt regression")
            start = datetime.fromisoformat(previous["last_sample_utc"])
            require(25 <= (end-start).total_seconds() <= 35, "clock discontinuity")
        restarts = row["restarts"]
        require(row["epoch"] == 1+len(restarts) and len(restarts) == int(i >= 20)
                and restarts[:len(prior)] == prior, "restart history changed")
        if i == 20:
            restart, = restarts
            require(restart["reason"] == "planned_kill" and start <= datetime.fromisoformat(restart["utc"]) <= end
                    and 0 < restart["downtime_seconds"] <= (end-start).total_seconds(), "invalid restart")
        prior = restarts


def compare(root):
    with (root/"samples.jsonl").open("rb") as stream:
        raw = [stream.readline() for _ in range(72)]
    require(all(line.endswith(b"\n") for line in raw), "incomplete sample")
    rows = list(map(json.loads, raw))
    validate(rows)
    preflight = json.loads((root/"preflight.json").read_text())
    require(preflight["sample_interval"] == 30 and preflight["interfaces"] == ["lo"]
            and preflight["model"] == "script", "different cohort")
    cycles = []
    for n, seconds in enumerate(ENDS, 1):
        result = report(root, seconds)
        verified = result["verified"]
        index = seconds//30
        end = rows[index]
        require(result["prefix_sha256"] == hashlib.sha256(b"".join(raw[:index+1])).hexdigest(),
                "sample prefix changed")
        require(verified["verified_exercises"] == n and verified["first_check_epochs"] == [1]*min(n,2)+[2]*max(n-2,0),
                "unexpected exercise epoch")
        if n == 1:
            continue  # Startup has no preceding closed window.
        begin = rows[index-10]
        cycles.append(dict(exercise=n, effects=end["effect_count"]-begin["effect_count"],
                           restart=end["epoch"] != begin["epoch"],
                           seconds=round(end["wall_seconds"]-begin["wall_seconds"], 2),
                           sampled_cpu_seconds=round(end["sampled_process_cpu_seconds"]
                                                     -begin["sampled_process_cpu_seconds"], 4),
                           peak_sampled_rss_bytes=max(r["rss_bytes"] for r in rows[index-9:index+1]),
                           lag_seconds=verified["due_to_completion_seconds"][-1]))
    return dict(start=rows[0]["start_utc"], samples_sha256=result["prefix_sha256"],
                ledger_sha256=verified["ledger_sha256"], downtime_seconds=rows[-1]["restarts"][0]["downtime_seconds"],
                cycles=cycles, energy_joules=None)


if __name__ == "__main__":
    print(json.dumps([compare(Path(root)) for root in sys.argv[1:]], indent=2))
