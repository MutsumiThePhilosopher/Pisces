"""Measure a bounded, locally exercised Headlong process over real wall time."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

from ledger import encode
from prediction_replay import event
from runtime import PROFILE, request
from soak_status import boot_id, start_ticks


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def process_sample(roots):
    rows = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            pid = int(stat.parent.name)
            rows[pid] = (int(fields[1]), int(fields[19]), int(fields[11]) + int(fields[12]), int(fields[21]))
        except (OSError, ValueError, IndexError):
            continue
    selected = set(roots)
    while True:
        descendants = {pid for pid, (parent, *_values) in rows.items() if parent in selected}
        if descendants <= selected:
            break
        selected.update(descendants)
    processes = {pid: rows[pid] for pid in selected if pid in rows}
    ticks = {(pid, start): cpu for pid, (_, start, cpu, _) in processes.items()}
    rss = sum(row[3] for row in processes.values()) * os.sysconf("SC_PAGE_SIZE")
    return ticks, max(rss, 0), len(processes)


def write_atomic(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Soak:
    def __init__(self, args):
        self.args = args
        self.root = args.evidence.resolve()
        self.root.mkdir(mode=0o700, parents=True)
        self.state = self.root / "state"
        self.control = self.state / "control.sock"
        self.process = None
        self.stopping = False
        self.expected = {}
        self.last_ticks = {}
        self.cpu_ticks = 0
        self.peak_rss = 0
        self.restarts = []
        interfaces = {line.split(":", 1)[0].strip() for line in Path("/proc/self/net/dev").read_text().splitlines()[2:]}
        self.network_scope = "loopback-only" if interfaces <= {"lo"} else "local-only"
        self.started = timestamp()
        with sqlite3.connect(":memory:") as connection:
            source = connection.execute("SELECT sqlite_source_id()").fetchone()[0]
        write_atomic(self.root / "preflight.json", {"utc": self.started, "sqlite": sqlite3.sqlite_version,
                     "sqlite_source_id": source, "disk_free_bytes": shutil.disk_usage(self.root).free,
                     "model": args.model, "network_scope": self.network_scope, "interfaces": sorted(interfaces),
                     "supervisor_pid": os.getpid(), "supervisor_start_ticks": start_ticks(os.getpid()),
                     "boot_id": boot_id(), "sample_interval": args.sample_interval,
                     "gpu_device_visible": Path("/dev/nvidia0").exists()})

    def ask(self, command, **fields):
        return request(self.control, {"command": command, **fields}, timeout=5)

    def start(self):
        with (self.root / "controller.log").open("a") as log:
            self.process = subprocess.Popen([sys.executable, PROFILE / "runtime.py", "--state", self.state,
                                             "run", "--model", self.args.model], stdout=log, stderr=log)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"controller exited with {self.process.returncode}")
            try:
                self.ask("status")
                return
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(.1)
        raise RuntimeError("controller failed to become ready")

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)

    def restart(self, reason):
        at = time.monotonic()
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=10)
        self.start()
        self.restarts.append({"utc": timestamp(), "reason": reason, "downtime_seconds": round(time.monotonic() - at, 3)})
        self.last_ticks = {}

    def ingest(self, record):
        result = self.ask("event", event=record)
        if result["status"] != "applied":
            raise RuntimeError(f"soak event {record['id']} was {result['status']}")

    def exercise(self):
        now = int(time.time())
        version = len(self.expected) + 1
        if version == 1:
            self.ingest(event("health", "soak-healthy", {"healthy": True}, at=now))
            for action in ("check", "continue"):
                self.ingest(event("grant", f"soak-grant-{action}", {"action": action, "allowed": True}, at=now))
        identifier = f"soak-{version}"
        self.ingest(event("expectation", identifier, {"label": "Periodic simulated check", "due": now + 3},
                          version=version, at=now))
        found = bool(version % 2)
        self.ingest(event("lookup", f"world-{version}", {"expected_version": version, "found": found}, version=version, at=now))
        self.expected[identifier] = {"check"} if found else {"check", "continue"}

    def sample(self, elapsed, status="running"):
        view = self.ask("status")
        dispatcher = self.state / "run" / "dispatcher.pid"
        roots = [self.process.pid]
        if dispatcher.exists():
            roots.append(int(dispatcher.read_text()))
        ticks, rss, process_count = process_sample(roots)
        self.cpu_ticks += sum(max(0, cpu - self.last_ticks.get(key, 0)) for key, cpu in ticks.items())
        self.last_ticks = ticks
        self.peak_rss = max(self.peak_rss, rss)
        observed = {identifier: set() for identifier in self.expected}
        for effect in view["effects"]:
            actions = observed[effect["expectation"]]
            if effect["action"] in actions or effect["action"] not in self.expected[effect["expectation"]]:
                raise RuntimeError(f"unexpected or duplicate workbench effect {effect['expectation']}")
            actions.add(effect["action"])
        summary = {"status": status, "start_utc": self.started, "last_sample_utc": timestamp(),
                   "target_seconds": self.args.duration, "wall_seconds": round(elapsed, 2), "model": self.args.model,
                   "network_scope": self.network_scope, "epoch": view["epoch"], "process_count": process_count,
                   "rss_bytes": rss, "peak_sampled_rss_bytes": self.peak_rss,
                   "sampled_process_cpu_seconds": round(self.cpu_ticks / os.sysconf("SC_CLK_TCK"), 4),
                   "exercise_count": len(self.expected), "finished_exercises": sum(
                       actions == self.expected[identifier] for identifier, actions in observed.items()),
                   "effect_count": len(view["effects"]), "receipts": len(view["receipts"]), "restarts": self.restarts}
        write_atomic(self.root / "summary.json", summary)
        with (self.root / "samples.jsonl").open("a", encoding="utf-8") as output:
            output.write(encode(summary) + "\n")
        return summary

    def restored_integrity(self):
        with sqlite3.connect(f"file:{self.state / 'control.sqlite3'}?mode=ro", uri=True) as source:
            with sqlite3.connect(self.root / "restored.sqlite3") as target:
                source.backup(target)
                return target.execute("PRAGMA integrity_check").fetchone()[0]

    def run(self):
        start = next_exercise = next_sample = time.monotonic()
        try:
            self.start()
            start = next_exercise = next_sample = time.monotonic()
            while not self.stopping:
                now = time.monotonic()
                elapsed = now - start
                if elapsed >= self.args.duration:
                    break
                if self.process.poll() is not None:
                    if sum(item["reason"] == "unexpected_exit" for item in self.restarts) >= 2:
                        raise RuntimeError("repeated controller exits")
                    self.restart("unexpected_exit")
                if self.args.restart_at and elapsed >= self.args.restart_at and not any(
                        item["reason"] == "planned_kill" for item in self.restarts):
                    self.restart("planned_kill")
                if now >= next_exercise and elapsed + 8 < self.args.duration:
                    self.exercise()
                    next_exercise = now + self.args.exercise_interval
                if now >= next_sample:
                    self.sample(elapsed)
                    next_sample = now + self.args.sample_interval
                time.sleep(min(1, max(.05, min(next_sample, next_exercise) - now)))
            status = "stopped" if self.stopping else "complete"
            summary = self.sample(time.monotonic() - start, status)
            summary["backup_integrity"] = self.restored_integrity()
            if not self.stopping and (summary["finished_exercises"] != len(self.expected)
                                      or summary["backup_integrity"] != "ok"):
                summary["status"] = "incomplete"
            write_atomic(self.root / "summary.json", summary)
            return summary
        except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error, subprocess.SubprocessError) as error:
            path = self.root / "summary.json"
            summary = json.loads(path.read_text()) if path.exists() else {"start_utc": self.started}
            summary.update(status="failed", error=str(error), wall_seconds=round(time.monotonic() - start, 2))
            write_atomic(path, summary)
            return summary
        finally:
            self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--duration", type=int, default=86400)
    parser.add_argument("--sample-interval", type=int, default=30)
    parser.add_argument("--exercise-interval", type=int, default=300)
    parser.add_argument("--restart-at", type=int)
    parser.add_argument("--model", choices=("script", "local-language"), default="script")
    args = parser.parse_args()
    if args.duration < 10 or args.sample_interval < 1 or args.exercise_interval < 8:
        parser.error("duration must allow a trial, and intervals must allow the workbench to settle")
    os.umask(0o077)
    soak = Soak(args)
    signal.signal(signal.SIGTERM, lambda *_: setattr(soak, "stopping", True))
    signal.signal(signal.SIGINT, lambda *_: setattr(soak, "stopping", True))
    result = soak.run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
