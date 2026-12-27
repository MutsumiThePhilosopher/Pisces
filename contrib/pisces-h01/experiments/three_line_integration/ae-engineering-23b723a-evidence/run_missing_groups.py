import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main/contrib/pisces-h01"
CARE = ROOT / "care/contrib/pisces-h01"
PYTHON = Path(sys.executable)
DEPS = PYTHON.parents[1] / "lib/python3.12/site-packages"
CHROMIUM = "/usr/bin/chromium"
OUT = ROOT / "runs"
LAUNCH = ROOT / "launch"
GROUPS = {
    "a-core": "run_ae_joint",
    "e-workflows": "run_ae_joint",
    "c": "run_ae_joint",
    "b": "run_ae_joint",
    "d": "run_ae_joint",
    "a-recall": "run_ae_joint",
    "e-sensing": "run_ae_sensing",
    "e-drift": "run_ae_joint",
    "b-late-proof": "run_ae_followups",
    "a-edit": "run_ae_followups",
    "source-feedback": "run_ae_followups",
    "a-board": "run_ae_joint",
    "c-window": "run_ae_updated_candidate",
    "d-recertification": "run_ae_followups",
    "e-stop": "run_ae_updated_candidate",
}


def run(group):
    module = GROUPS[group]
    command = [
        "bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--bind", str(OUT), "/mnt", "--chdir", str(MAIN), "--clearenv",
    ]
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0", "SHELLM_ENV": "local", "PYTHONPATH": ".:tests",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key, value in env.items():
        command.extend(["--setenv", key, value])
    command.extend([
        "--", str(PYTHON), "-B", "-m", f"experiments.cd.{module}", group, "/mnt",
        "--care-root", str(CARE), "--desktop-deps", str(DEPS), "--chromium", CHROMIUM,
    ])
    start = time.monotonic()
    print(f"START {group}", flush=True)
    with (LAUNCH / f"{group}.log").open("wb") as log:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    row = {"group": group, "module": module, "exit_code": result.returncode,
           "elapsed": round(time.monotonic() - start, 3)}
    (LAUNCH / f"{group}.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    print(f"DONE {group} status={result.returncode} elapsed={row['elapsed']}", flush=True)
    return row


def main():
    OUT.mkdir(exist_ok=True)
    LAUNCH.mkdir(exist_ok=True)
    groups = sys.argv[1:] or list(GROUPS)
    for group in groups:
        if (OUT / group).exists():
            raise ValueError(f"existing output for {group}")
    jobs = json.loads((ROOT / "plan.json").read_text())["worker_limit"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run, groups))
    return int(any(row["exit_code"] != 0 for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
