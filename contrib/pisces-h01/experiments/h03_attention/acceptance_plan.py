"""Prepare or run the pinned synthetic H03 suites and emit a JSON report."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from host_preflight import probe

HISTORICAL_PIN = "94d2c670024983debfaa21b6bff3812d1bf9accb"
SUITES = (
    ("offline_core", False, False, (
        "tests/test_context_budget_p0.py", "tests/test_dual_gateway.py",
        "tests/test_cognition_memory.py", "tests/test_signed_cue_recall.py",
    )),
    ("worker_and_continuity", True, False, (
        "tests/test_deep_tools.py", "tests/test_tool_withdrawal.py",
        "tests/test_cognitiond.py", "tests/test_scheduler_peer_relay.py",
        "tests/test_native_history.py",
    )),
    ("sealed_controller", True, True, (
        "tests/test_controlled_stop.py", "tests/test_period_controls.py",
    )),
)


def git(root, *argv):
    # Fixed subcommands and the exact recorded legacy pin; never fetch or update refs.
    return subprocess.run(
        ["git", "-C", str(root), *argv], capture_output=True, text=True, timeout=8, check=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Full expected commit")
    parser.add_argument("--run", action="store_true", help="Run eligible suites serially")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    commit = git(project, "rev-parse", "HEAD").stdout.strip()
    if len(args.commit) != 40 or commit != args.commit:
        parser.error("checked-out commit differs from the requested full commit")
    dirty = bool(git(project, "status", "--porcelain", "--untracked-files=normal").stdout.strip())
    if args.run and dirty:
        parser.error("run on a clean disposable checkout")
    host = probe()
    pin = git(project, "cat-file", "-e", HISTORICAL_PIN + "^{tree}").returncode == 0
    summary = {"schema": 1, "commit": commit, "clean": not dirty, "host": host,
               "historical_pin": pin, "scope": "offline_synthetic_only", "suites": []}
    with TemporaryDirectory(prefix="pisces-h03-run-") as home:
        env = {"HOME": home, "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "LANG": "C.UTF-8", "TZ": "UTC", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        for name, need_host, need_pin, paths in SUITES:
            row = {"name": name, "paths": paths, "status": "not_run"}
            summary["suites"].append(row)
            if need_host and not host["ready"]:
                row["reason"] = "host_preflight"
            elif need_pin and not pin:
                row["reason"] = "missing_historical_tree"
            elif args.run:
                # These test files use local/synthetic adapters only, not a live workspace.
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "pytest", "-q", "--tb=short", *paths],
                        cwd=project, env=env, text=True, capture_output=True,
                        timeout=600, check=False,
                    )
                    row.update(status="pass" if result.returncode == 0 else "fail",
                               exit=result.returncode, summary=result.stdout.splitlines()[-1:])
                except subprocess.TimeoutExpired:
                    row.update(status="timeout", reason="serial_time_limit")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    states = {row["status"] for row in summary["suites"]}
    if states & {"fail", "timeout"}:
        return 1
    return 3 if args.run and "not_run" in states else 0


if __name__ == "__main__":
    sys.exit(main())
