"""Report a reproducible prefix of a live soak without modifying its evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

COUNTERS = ("wall_seconds", "sampled_process_cpu_seconds", "finished_exercises",
            "exercise_count", "effect_count", "epoch", "peak_sampled_rss_bytes")
FIXED = ("start_utc", "model", "network_scope", "target_seconds")


def window(path, seconds):
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if rows:
                if any(row[k] != rows[0][k] for k in FIXED):
                    raise ValueError("different run in sample stream")
                if any(row[k] < rows[-1][k] for k in COUNTERS):
                    raise ValueError("counter regression")
            if row["exercise_count"] < row["finished_exercises"] or row["rss_bytes"] > row["peak_sampled_rss_bytes"]:
                raise ValueError("invalid sample")
            digest.update(line)
            rows.append(row)
            if row["wall_seconds"] >= seconds:
                break
    if not rows or rows[0]["wall_seconds"] != 0 or rows[-1]["wall_seconds"] < seconds or seconds <= 0:
        raise ValueError("requested prefix not available")
    end = rows[-1]
    finished = end["finished_exercises"]
    complete = finished and finished == end["exercise_count"]
    intervals = [b["wall_seconds"]-a["wall_seconds"] for a,b in zip(rows, rows[1:])]
    return dict(prefix_sha256=digest.hexdigest(), samples=len(rows), requested_seconds=seconds,
                last_sample=end, max_interval_seconds=round(max(intervals), 3),
                median_sampled_rss_bytes=median(r["rss_bytes"] for r in rows),
                sampled_cpu_seconds_per_finished=round(end["sampled_process_cpu_seconds"]/finished, 4)
                if complete else None, energy_joules=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args()
    print(json.dumps(window(args.directory / "samples.jsonl", args.seconds), indent=2))
