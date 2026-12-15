"""Feed measured, isolated CPU load into the native attention path."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

from attention_replay import seed
from duplex_replay import wait_for
from ledger import Ledger
from prediction_replay import event
from runtime import PROFILE, request

SAMPLE_SECONDS = .75
CPU_LIMIT_SECONDS = 1


def sample_worker(mode, cpu):
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT_SECONDS, CPU_LIMIT_SECONDS))
    if mode == "overrun":
        while True:
            pass

    wall_start = time.monotonic_ns()
    cpu_start = time.process_time_ns()
    if mode == "sleep":
        time.sleep(SAMPLE_SECONDS)
    else:
        end = wall_start + round(SAMPLE_SECONDS * 1e9)
        while time.monotonic_ns() < end:
            pass
    cpu_ns = time.process_time_ns() - cpu_start
    wall_ns = time.monotonic_ns() - wall_start
    print(json.dumps({"mode": mode, "cpu": cpu, "process_cpu_ns": cpu_ns, "wall_ns": wall_ns,
                      "cpu_busy_pct": min(100, round(cpu_ns / wall_ns * 100)), "observed_at": int(time.time())}))


def measure(mode, cpu):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    result = subprocess.run([sys.executable, __file__, "--worker", mode, "--cpu", str(cpu)], capture_output=True,
                            text=True, timeout=8)
    elapsed = round(time.monotonic() - started, 3)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = round(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 4)
    if mode == "overrun":
        assert -result.returncode in (signal.SIGKILL, signal.SIGXCPU)
        return {"hard_limit_cpu_seconds": CPU_LIMIT_SECONDS, "signal": signal.Signals(-result.returncode).name,
                "child_cpu_seconds": child_cpu, "wall_seconds": elapsed}
    result.check_returncode()
    return {**json.loads(result.stdout), "child_cpu_seconds_including_startup": child_cpu}


def first_wake(state, mode, sample, *, backdate=0):
    state.mkdir(mode=0o700)
    ledger = Ledger(state / "control.sqlite3", attention=mode)
    with closing(ledger.db):
        seed(ledger, None, now=sample["observed_at"])
        measurement = event("resource", "measured-load", {"cpu_busy_pct": sample["cpu_busy_pct"]},
                            subject="local-host", at=sample["observed_at"] - backdate)
        assert ledger.ingest(measurement)["status"] == "applied"

    with (state / "launcher.log").open("w") as log:
        process = subprocess.Popen([sys.executable, PROFILE / "runtime.py", "--state", state, "run",
                                    "--model","script","--attention", mode], stdout=log, stderr=log)

        def ask(command):
            return request(state / "control.sock", {"command": command}, timeout=4)

        def receipt_for_startup():
            view = ask("status")
            receipts = {row["candidate"]: row for row in view["receipts"]}
            for decision in view["candidates"]:
                if decision["trigger"] == "startup" and decision["id"] in receipts:
                    return decision, receipts[decision["id"]]
            return None

        try:
            decision, receipt = wait_for(process, receipt_for_startup)
            assert receipt["status"] == "applied"
            assert decision["workspace"]["consumed"]["action"] == receipt["action"]
            stopped_at = time.monotonic()
            assert ask("stop")["status"] == "stopping"
            stop_ack_ms = round((time.monotonic() - stopped_at) * 1000, 3)
            assert process.wait(timeout=15) == 0 and not (state / "control.sock").exists()
            return {"mode": mode, "measurement_record": measurement, "workspace": decision["workspace"],
                    "receipt": receipt, "stop_ack_ms": stop_ack_ms}
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)


def study(root):
    cpu = max(os.sched_getaffinity(0))
    samples = {"idle_before": measure("sleep", cpu), "busy": measure("busy", cpu), "idle_after": measure("sleep", cpu)}
    assert samples["idle_before"]["cpu_busy_pct"] <= 10 and samples["idle_after"]["cpu_busy_pct"] <= 10
    assert samples["busy"]["cpu_busy_pct"] >= 75, "observed busy load did not reach the predeclared threshold"
    guard = measure("overrun", cpu)
    setup = (("idle_before", "competition", "idle_before", 0, "associate"),
             ("busy", "competition", "busy", 0, "rest"),
             ("same_busy_masked", "no-load", "busy", 0, "associate"),
             ("busy_backdated", "competition", "busy", 121, "associate"),
             ("idle_after", "competition", "idle_after", 0, "associate"))
    trials = {}
    for name, mode, sample, backdate, expected in setup:
        result = first_wake(root / name, mode, samples[sample], backdate=backdate)
        assert result["receipt"]["action"] == expected, (name, result)
        trials[name] = result
    assert trials["busy"]["measurement_record"] == trials["same_busy_masked"]["measurement_record"]
    assert trials["busy"]["workspace"]["consumed"]["refs"] == ["measured-load"]
    for name in ("same_busy_masked", "busy_backdated"):
        assert trials[name]["workspace"]["measurement"] is None

    interfaces = sorted(line.split(":", 1)[0].strip() for line in Path("/proc/self/net/dev").read_text().splitlines()[2:])
    return {"protocol": "measured-process-cpu-attention-v1", "measurement_scope": "single_pinned_fixture_process",
            "interfaces": interfaces, "gpu_device_visible": Path("/dev/nvidia0").exists(),
            "samples": samples, "kernel_cpu_guard": guard, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("sleep", "busy", "overrun"), help=argparse.SUPPRESS)
    parser.add_argument("--cpu", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.cpu is None:
            parser.error("the worker requires an allowed CPU number")
        sample_worker(args.worker, args.cpu)
        return
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-resource-") as scratch:
        root = args.evidence.resolve() if args.evidence else Path(scratch)
        if args.evidence:
            root.mkdir(mode=0o700, parents=True)
        report = json.dumps(study(root), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
