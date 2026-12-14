"""Check a soak's recorded result against its live supervisor."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def start_ticks(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] in {"Z", "X"} else int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def supervisor_alive(directory, preflight):
    pid = preflight["supervisor_pid"]
    current_boot = boot_id() if preflight.get("boot_id") else None
    if current_boot and preflight["boot_id"] != current_boot:
        return False
    current = start_ticks(pid)
    if current is None:
        return False
    if preflight.get("supervisor_start_ticks") is not None:
        return current == preflight["supervisor_start_ticks"]
    try:
        process = Path("/proc") / str(pid)
        command = (process / "cmdline").read_bytes().split(b"\0")
        cwd = (process / "cwd").readlink()
    except OSError:
        return False
    return (any(fragment.endswith(b"/soak.py") or fragment == b"soak.py" for fragment in command)
            and any(flag == b"--evidence" and (cwd / value.decode(errors="surrogateescape")).resolve() == directory
                    for flag, value in zip(command, command[1:])))


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def inspect(directory):
    directory = directory.resolve()
    preflight = read_json(directory / "preflight.json")
    summary_path = directory / "summary.json"
    summary = read_json(summary_path)
    alive = supervisor_alive(directory, preflight) if preflight else None
    if alive is False:
        # A graceful finish can publish its final sample just after the first read.
        summary = read_json(summary_path)
    recorded = summary["status"] if summary else None
    status = recorded
    if recorded is None or recorded == "running":
        if alive is None:
            status = "unverified"
        elif not alive:
            status = "interrupted"
        elif summary is None:
            status = "starting"
        else:
            last = datetime.fromisoformat(summary["last_sample_utc"])
            delay = (datetime.now(timezone.utc) - last).total_seconds()
            limit = max(90, 3 * preflight.get("sample_interval", 30))
            status = "sampling_delayed" if delay > limit else "running"
    return {"effective_status": status, "supervisor_alive": alive, "recorded": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.evidence), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
