"""Count CPU time for a whole isolated, reaped short run including supervision."""

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def measure(root, model):
    command = [sys.executable, HERE / "reap.py", "unshare", "--user", "--map-root-user", "--net",
               sys.executable, HERE / "soak.py", "--evidence", root, "--duration", "39",
               "--sample-interval", "3", "--exercise-interval", "14", "--model", model]
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    child = subprocess.run(command, stdout=subprocess.DEVNULL)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    elapsed = time.monotonic() - start
    summary = json.loads((root / "summary.json").read_text())
    preflight = json.loads((root / "preflight.json").read_text())
    user = after.ru_utime - before.ru_utime
    system = after.ru_stime - before.ru_stime
    valid = (child.returncode == 0 and summary["status"] == "complete"
             and summary["finished_exercises"] == summary["exercise_count"] == 3
             and summary["effect_count"] == 4 and summary["backup_integrity"] == "ok"
             and summary["network_scope"] == "loopback-only" and not preflight["gpu_device_visible"]
             and not summary["restarts"])
    return dict(model=model, valid=valid, exit_code=child.returncode, wall_seconds=round(elapsed, 3),
                user_seconds=round(user, 4), system_seconds=round(system, 4),
                cpu_seconds_per_exercise=round((user+system)/3, 4) if valid else None,
                energy_joules=None, summary=summary, gpu_device_visible=preflight["gpu_device_visible"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(mode=0o700)
    reports = []
    for model in ("script", "local-language"):
        report = measure(args.directory / model, model)
        reports.append(report)
        (args.directory / "cost.json").write_text(json.dumps(reports, indent=2)+"\n")
        print(model, report["valid"], report["cpu_seconds_per_exercise"], flush=True)
    sys.exit(int(not all(row["valid"] for row in reports)))
