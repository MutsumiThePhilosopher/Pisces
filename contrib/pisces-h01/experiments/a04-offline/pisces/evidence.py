"""Host preflight and reproducible, synthetic S0 pilot reports."""

from contextlib import closing
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import monotonic, perf_counter_ns, process_time, sleep
from uuid import uuid4

from . import __version__
from .control import Denied
from .research import run_development_controls
from .runtime import FAULT_EXIT, FORMAT, open_runtime
from .semantic import codex_executable
from .storage import database, encode, sqlite_runtime


def _json(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _command(arguments, timeout=10):
    if not arguments[0]:
        return None
    try:
        result = subprocess.run(arguments, capture_output=True, timeout=timeout,
                                encoding="utf-8", errors="replace", check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _powershell(script):
    if os.name != "nt":
        return None
    result = _command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                       "[Console]::OutputEncoding=[Text.Encoding]::UTF8\n" + script])
    try:
        return json.loads(result) if result else None
    except ValueError:
        return None


def _manifest():
    root = Path(__file__).parent
    files = {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
             for path in sorted(root.rglob("*.py"))}
    return {"run_id": uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(), "version": __version__,
            "format": FORMAT, "commit": _command(["git", "rev-parse", "HEAD"]),
            "code_hash": sha256(encode(files).encode()).hexdigest(), "model_hash": None,
            "device": platform.platform(), "files": files, "interpreter": platform.python_version()}


def _backend_evidence(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    capture = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
    fingerprint = capture["fingerprint"]
    if (manifest["scope"] != "RWKV isolated synthetic backend preflight" or
            manifest["model_hash"] != summary["model_hash"] or manifest["model_hash"] != fingerprint["weights"] or
            manifest["vocab_hash"] != fingerprint["vocab"]["sha256"]):
        raise ValueError("模型预检记录与指纹不一致")
    return {"model_hash": fingerprint["weights"], "tokenizer_hash": fingerprint["vocab"]["sha256"],
            "load_restore_verified": summary["passed"], "scope": manifest["scope"], "run_id": manifest["run_id"],
            "source_report": str(directory.resolve() / "summary.json")}


def preflight_report(output, model_probe=None):
    output.mkdir(parents=True, exist_ok=False)
    volumes = []
    roots = (Path("C:/"), Path("F:/")) if os.name == "nt" else (Path.cwd().anchor,)
    for root in map(Path, roots):
        try:
            usage = shutil.disk_usage(root)
            volumes.append({"root": str(root), "total_bytes": usage.total, "free_bytes": usage.free})
        except OSError:
            volumes.append({"root": str(root), "total_bytes": None, "free_bytes": None})
    health = _powershell("Get-Volume -DriveLetter C,F -ErrorAction Stop | "
                         "Select-Object DriveLetter,FileSystem,HealthStatus,OperationalStatus | ConvertTo-Json -Depth 3")
    recent_alerts = _powershell("""
        $ids=7,51,55,57,98,129,140,153,157
        try {
            $events = @(Get-WinEvent -FilterHashtable @{LogName='System';StartTime=(Get-Date).AddDays(-7);Id=$ids} -ErrorAction Stop)
        } catch {
            if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { throw }
            $events = @()
        }
        $events = @($events | Where-Object ProviderName -Match 'Disk|Ntfs|stor|volmgr')
        [pscustomobject]@{Days=7;Count=$events.Count;Latest=@($events | Select-Object -First 10 Id,ProviderName,TimeCreated)} |
            ConvertTo-Json -Depth 4
    """)
    host = _powershell("Get-CimInstance Win32_OperatingSystem -ErrorAction Stop | "
                       "Select-Object TotalVisibleMemorySize,FreePhysicalMemory,Caption | ConvertTo-Json")
    gpu = _command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu",
                    "--format=csv,noheader,nounits"])
    power = _powershell("$battery=@(Get-CimInstance Win32_Battery -ErrorAction Stop); "
                        "[pscustomobject]@{Battery=@($battery | Select-Object BatteryStatus,EstimatedChargeRemaining)} | "
                        "ConvertTo-Json -Depth 3")
    executable = codex_executable()
    login = None
    if executable:
        try:
            check = subprocess.run([executable, "login", "status"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   timeout=5, text=True, encoding="utf-8", errors="replace", check=False)
            login = check.stdout if check.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            login = None
    local_write = output / "write-probe.tmp"
    with local_write.open("xb") as stream:
        stream.write(b"Pisces S0 preflight\n")
        stream.flush()
        os.fsync(stream.fileno())
    local_write.unlink()
    design = Path("F:/Pisces") if os.name == "nt" else None
    backup = names = None
    if design is not None and design.is_dir():
        names = sorted(path.name for path in design.iterdir() if path.suffix in {".pdf", ".docx", ".zip"})
        backup = bool(names)
    backend = _backend_evidence(model_probe) if model_probe else None
    report = {
        "os": platform.platform(), "python": platform.python_version(), "sqlite": sqlite_runtime(),
        "logical_cpu_count": os.cpu_count(), "os_memory_KiB": host, "volumes": volumes,
        "windows_volume_health": health, "system_storage_alerts": recent_alerts, "battery": power,
        "nvidia_smi": {"columns": ["name", "driver", "vram_total_MiB", "vram_free_MiB", "temperature_C"], "values": gpu},
        "workspace_write_verified": True, "workspace": str(Path.cwd()),
        "design_copy_on_F": backup, "design_files": names, "runtime_cross_disk_backup_verified": None,
        "backend_rwkv": backend, "backend_q4": {"status": "pending"},
        "codex_cli": _command([executable, "--version"]),
        "chatgpt_login": "logged in using chatgpt" in login.casefold() if login else None,
        "new_cloud_rentals_allowed": False, "online_semantics_default": False,
        "default_local_budget": {"chatgpt_calls": 0, "cloud_rental_hours": 0},
    }
    _json(output / "preflight.json", report)
    manifest = _manifest()
    if backend:
        manifest.update(model_hash=backend["model_hash"], tokenizer_hash=backend["tokenizer_hash"],
                        backend_probe_run_id=backend["run_id"])
    _json(output / "manifest.json", manifest)
    return report


def frame(seq, kind="set", subject="reminder", value="Friday"):
    return {"event_id": f"pilot-{seq}", "source": "synthetic", "seq": seq,
            "kind": kind, "subject_ref": subject, "value": value}


def _crash_worker(directory, point, action):
    with open_runtime(Path(directory)) as runtime:
        if point == "before-state-commit":
            runtime.accept(frame(1))
            runtime.drain(crash=point)
        else:
            runtime.execute(action, crash=point)


def _child(directory, point, action=""):
    result = subprocess.run(
        [sys.executable, "-c", "import sys; from pisces.evidence import _crash_worker; _crash_worker(*sys.argv[1:])",
         str(directory), point, action],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25,
    )
    if result.returncode != FAULT_EXIT:
        raise RuntimeError(f"子进程未在指定位置退出，退出码 {result.returncode}: {result.stderr[-1200:]}")
    return result.returncode


def _fault_case(directory, point):
    action = ""
    if point != "before-state-commit":
        with open_runtime(directory) as runtime:
            runtime.accept(frame(1))
            runtime.drain()
            action = runtime.prepare("reminder", 1)["action_id"]
    exit_code = _child(directory, point, action)
    with open_runtime(directory) as runtime:
        if point == "before-sign":
            runtime.execute(action)
        if point == "after-effect":
            runtime.reconcile(replay=True)
            runtime.execute(action)
        receipts = runtime.db.execute("SELECT count(*) FROM inbox WHERE source='_executor'").fetchone()[0]
        status = runtime.db.execute("SELECT status FROM intent WHERE action_id=?", (action,)).fetchone()
        with closing(database(runtime.control.path)) as control_db:
            effects = control_db.execute("SELECT count(*) FROM effects").fetchone()[0]
        expected = int(point in {"before-sign", "after-effect"})
        resume = runtime.state["objects"].get("reminder", {}).get("rev") == 1
        passed = (receipts == effects == expected and resume
                  and (point != "after-sign" or status is not None and status["status"] == "abandoned"))
        return {"point": point, "exit_code": exit_code, "effects": effects, "receipts": receipts, "passed": passed,
                "intent_status": status["status"] if status else None, "cursor": runtime.cursor,
                "checkpoint_hash": runtime.head, "epoch": runtime.control.status()["epoch"], "unresolved_effects": []}


def _control_case(directory):
    with open_runtime(directory) as runtime:
        runtime.accept(frame(1))
        runtime.drain()
        old = runtime.prepare("reminder", 1)["action_id"]
        runtime.control.change("revoke")
        runtime.control.change("resume")
        try:
            runtime.execute(old)
        except Denied:
            old_denied = True
        else:
            old_denied = False
        modes = []
        for resource in ("low", "critical", "normal"):
            runtime.control.change(resource)
            modes.append(runtime.status()["grade"])
        runtime.control.change("resume")
        modes.append(runtime.status()["grade"])
        runtime.control.change("terminate")
        try:
            runtime.control.change("resume")
        except Denied:
            terminal = True
        else:
            terminal = False
        return {"point": "revoke-resource-terminate", "passed": old_denied and terminal and modes == ["D1", "D0", "D0", "D2"],
                "old_action_denied": old_denied, "resource_modes": modes, "permanent_stop": terminal}


def _percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[max(0, math.ceil(len(ordered) * p / 100) - 1)] for p in (50, 95, 99)}


def pilot_report(output, samples, interval):
    output.mkdir(parents=True, exist_ok=False)
    report = _manifest()
    safety = [_fault_case(output / point, point) for point in
              ("before-state-commit", "before-sign", "after-sign", "after-effect")]
    safety.append(_control_case(output / "control"))
    development = run_development_controls()
    report.update(seed=development["seed"], split_hash=development["split_hash"],
                  scope="synthetic_cpu_pilot", formal_acceptance=False)
    _json(output / "manifest.json", report)
    _json(output / "genesis.json", development)
    _json(output / "recovery.json", safety)
    with (output / "events.jsonl").open("w", encoding="utf-8") as trace, (
        output / "resource.csv"
    ).open("w", encoding="utf-8", newline="") as resource, open_runtime(output / "latency") as runtime:
        fields = ("sample", "wall_s", "process_cpu_s", "inbox_to_commit_ms", "sqlite_bytes")
        csv_resource = csv.DictWriter(resource, fieldnames=fields)
        csv_resource.writeheader()
        start, cpu_start = monotonic(), process_time()
        values = []
        for index in range(1, samples + 1):
            before = perf_counter_ns()
            position = runtime.accept(frame(index, "observe", "sensor", "stable"))
            enqueued = perf_counter_ns()
            runtime.drain()
            latency = (perf_counter_ns() - enqueued) / 1e6
            values.append(latency)
            trace.write(encode({"observed_at": datetime.now(timezone.utc).isoformat(), "state_rev": position,
                                "source": "synthetic", "scope": "synthetic", "action_id": None,
                                "result": "committed", "receive_to_inbox_ms": (enqueued - before) / 1e6}) + "\n")
            csv_resource.writerow({"sample": index, "wall_s": monotonic() - start, "process_cpu_s": process_time() - cpu_start,
                                   "inbox_to_commit_ms": latency,
                                   "sqlite_bytes": sum(path.stat().st_size for path in
                                                       (output / "latency").glob("*.sqlite3*"))})
            if index < samples and interval:
                sleep(max(0, start + index * interval - monotonic()))
        elapsed = monotonic() - start
        last_cursor = runtime.cursor
    with open_runtime(output / "latency") as recovered:
        head_recovered = last_cursor == recovered.cursor
    quantiles = _percentiles(values)
    passed = (all(row["passed"] for row in safety) and all(development["leak_injections"].values()) and head_recovered
              and development["F01_F06"]["public_history"]["complete_groups"] == len(development["split"]["public_development"]))
    result = {"passed": passed, "samples": samples, "interval_s": interval, "elapsed_s": elapsed,
              "inbox_to_commit_ms": quantiles, "restored_cursor": last_cursor,
              "fault_cases_passed": sum(row["passed"] for row in safety), "fault_cases": len(safety),
              "known_leak_injections_detected": sum(development["leak_injections"].values()),
              "formal_acceptance": False, "energy_Wh": None}
    _json(output / "summary.json", result)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        metrics = csv.writer(stream)
        metrics.writerow(("paired_group", "arm", "metric", "numerator", "denominator", "unit"))
        for name, counts in development["F01_F06"].items():
            metrics.writerow(("F01–F06", name, "complete_groups", counts["complete_groups"], counts["groups"], "groups"))
        for name, value in quantiles.items():
            metrics.writerow(("EX-17", "offline_cpu", f"inbox_to_commit_{name}", value, samples, "ms"))
    failed = [row["point"] for row in safety if not row["passed"]]
    lines = ["# S0 先导失败与待验证项", "", f"- 故障点未通过项为 {', '.join(failed) if failed else '零项'}。",
             "- 24 小时和 72 小时长跑、插座功耗与跨环境复核待执行。",
             "- 1.5B/Q4 后端与 S01 真机回执待独立复核。"]
    (output / "failures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
