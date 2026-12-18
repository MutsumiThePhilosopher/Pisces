"""Build matched, immutable A–E trials and bound every process tree from outside."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from pisces_h01.codec import (Fault, Rejected, canonical, hashed, millis, number, parse, require)
from pisces_h01.config import write_private
from sandbox import baseline
from sandbox.profile import preflight
from .design import GROUPS, SCENARIOS, SEEDS, VERSION, generate, plan

REPO = Path(__file__).resolve().parents[3]
ENTRY = "/h01/contrib/pisces-h01/experiments/worker.py"


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", "-C", REPO, *args], text=True,
                                   stderr=subprocess.DEVNULL).strip()


def snapshot(dest, ref):
    dest.mkdir()
    with tempfile.TemporaryFile() as f:
        subprocess.run(["git", "--no-replace-objects", "-C", REPO, "archive", "--format=tar", ref],
                       stdout=f, check=True)
        f.seek(0)
        subprocess.run(["tar", "-x", "--no-same-owner", "-C", dest], stdin=f, check=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def isolation(root, weights=None, env=None):
    if not shutil.which("bwrap") or platform.system() != "Linux":
        raise Fault("linux_bwrap_required")
    require(os.geteuid() != 0, "unprivileged_user_required")
    cmd = ["bwrap", "--unshare-all", "--unshare-user", "--die-with-parent", "--new-session",
           "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--dev", "/dev", "--proc", "/proc", "--dir", "/etc",
           "--ro-bind", "/etc/alternatives", "/etc/alternatives",
           "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
           "--size", str(128*1024**2), "--tmpfs", "/tmp",
           "--size", str(384*1024**2), "--tmpfs", "/trial",
           "--ro-bind", str(root / "h00"), "/h00",
           "--ro-bind", str(root / "h01"), "/h01"]
    if weights:
        cmd += ["--ro-bind", str(weights), "/model/weights.gguf",
                "--ro-bind", str(env), "/model/env"]
    return cmd + ["--chdir", "/trial", "--", "/usr/bin/prlimit", "--core=0", "--nofile=512",
                  "--fsize=67108864", "--nproc=512", "--as="+str((weights.stat().st_size
                  if weights else 0)+8*1024**3), "/usr/bin/python3", "-I", ENTRY]


def execute(cmd, spec, limit):
    t = time.monotonic()
    env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC", USER="research", HOME="/trial")
    # No path from the worker back to the host. A trial-scoped PID namespace
    # stops all descendants on timeout, including detached session leaders.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env) as p:
        try:
            out, err = p.communicate(canonical(spec).encode(), timeout=limit)
            result = parse(out, 8*1024*1024)
            require(type(result) is dict and type(result.get("ok")) is bool, "invalid_trial")
            if p.returncode:
                result["ok"] = False
        except subprocess.TimeoutExpired:
            p.kill()
            _, err = p.communicate()
            result = dict(ok=False, failures=[dict(reason="hard_timeout")])
        except Rejected:
            result = dict(ok=False, failures=[dict(reason="no_verified_result")])
        except BaseException:
            p.kill()
            p.communicate()
            raise
    result.update(tag=spec["tag"], mode=spec["mode"], exit=p.returncode,
                  observer_elapsed=round(time.monotonic()-t, 3),
                  stderr_digest=hashlib.sha256(err).hexdigest() if err else None)
    if not result["ok"] and b"bwrap:" in err:
        result.setdefault("failures", []).append(dict(reason="namespace_error"))
    return result


def summarize(records, manifest):
    mode = manifest["mode"]
    counts = Counter((r["case"], r["arm"]) for r in records)
    by_tag = {r["tag"]: r for r in records}
    comparisons = []
    for trial in manifest["trials"]:
        if trial["arm"] not in GROUPS or trial["arm"] == "A":
            continue
        a, b = by_tag.get(trial["tag"][:-1]+"A"), by_tag.get(trial["tag"])
        if not (a and b and a.get("ok") and b.get("ok")):
            continue
        require(a["world_hash"] == b["world_hash"] == trial["world_hash"]
                and a["model"] == b["model"], "unmatched_trial")
        diff = dict(original=a["tag"], treatment=b["tag"],
                    elapsed_delta_s=round(b["elapsed"]-a["elapsed"], 3),
                    calls_delta=b["budget"]["calls_used"]-a["budget"]["calls_used"])
        if mode == "gguf":
            diff.update(choice_types_differ=a["choice_types"] != b["choice_types"],
                        token_deltas={k: b["usage"][k]-a["usage"][k] for k in ("in_tok", "out_tok")})
        comparisons.append(diff)
    histories = []
    for item in records:
        if item["case"] != "B05" or item["history"] or not item["ok"]:
            continue
        other = by_tag.get(f"B05-{item['seed']}-1-{item['arm']}")
        if other and other["ok"]:
            left, right = item["observations"], other["observations"]
            require(left["input_sha256"] == right["input_sha256"], "input_mismatch")
            a, b = left["decision_hash"], right["decision_hash"]
            histories.append(dict(pair=[item["tag"], other["tag"]],
                                  changed=(a != b) if a and b and mode == "gguf" else None))
    return dict(mode=mode, behavior_experiment="attempted" if mode == "gguf" else "not_run",
                planned=len(manifest["trials"]), attempted=len(records),
                completed=sum(r["ok"] for r in records),
                failures=[dict(tag=r["tag"], reasons=r.get("failures")) for r in records if not r["ok"]],
                groups={f"{k[0]}-{k[1]}": v for k, v in sorted(counts.items())},
                paired_costs=comparisons, paired_histories=histories)


def options(argv):
    a = argparse.ArgumentParser(description="Matched native A–E experiments. Default: plan only.",
                                allow_abbrev=False)
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="offline adapter, no behavioral results")
    mode.add_argument("--live-local", action="store_true", help="authorized local CPU GGUF only")
    a.add_argument("--cases", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    a.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a.add_argument("--out", type=Path, help="new private directory")
    a.add_argument("--weights", type=Path)
    a.add_argument("--weights-sha256")
    a.add_argument("--venv", type=Path, help="dedicated llama-cpp-python venv on system Python")
    a.add_argument("--authorize-local-inference", action="store_true")
    a.add_argument("--max-calls", type=int, help="per trial")
    a.add_argument("--max-output", type=int, help="tokens per completion")
    a.add_argument("--seconds", type=int, help="per trial wall limit, entire PID namespace")
    a.add_argument("--free-seconds", type=int, help="B03 free observation duration")
    a.add_argument("--total-calls", type=int, help="hard upper bound across all arms")
    a.add_argument("--total-seconds", type=int, help="wall deadline for the batch")
    args = a.parse_args(argv)
    require(0 < len(args.seeds) <= 64 and len(set(args.seeds)) == len(args.seeds)
            and len(set(args.cases)) == len(args.cases), "unique_seeds_and_cases")
    for seed in args.seeds:
        number(seed, 0, 2**31-1, integer=True)
    if args.live_local:
        require(args.authorize_local_inference and args.venv and args.weights and args.weights_sha256,
                "live_authorization_required")
        require(all(v is not None for v in (args.max_calls, args.max_output, args.seconds,
                    args.total_calls, args.total_seconds)), "explicit_caps_required")
    else:
        require(not (args.venv or args.weights or args.authorize_local_inference or args.weights_sha256),
                "offline_only")
    return args


def run(argv):
    args = options(argv)
    live = args.live_local
    mode = "gguf" if live else "offline" if args.smoke else "plan"
    trials = list(plan(args.seeds, args.cases))
    def cap(key, default, lo, hi):
        n = getattr(args, key)
        return number(default if n is None else n, lo, hi, integer=True)
    calls = cap("max_calls", 32, 1, 2000)
    tokens = cap("max_output", 1024, 1, 4096)
    seconds = cap("seconds", 120, 10, 86400)
    total = cap("total_calls", calls * len(trials), 1, 10**7)
    duration = cap("total_seconds", seconds * len(trials), 1, 365*86400)
    free = cap("free_seconds", min(12, seconds-2) if not live else max(3, seconds//2), 2, seconds-2)
    require(total >= calls * len(trials), "insufficient_batch_calls")
    if live:
        # Refuse before opening any weights or starting a trial. In particular
        # shellm's Linux termination path needs CONFIG_PROC_CHILDREN.
        require(preflight()["live_ready"], "live_isolation_unavailable")
    ref = git("rev-parse", "HEAD")
    for spec in trials:
        spec["world_hash"] = hashed(generate(spec["case"], spec["seed"], spec["history"]))
    h00 = baseline.resolve(REPO)
    manifest = dict(version=VERSION, mode=mode, h00=baseline.UPSTREAM, h00_checkout=h00,
                    h00_tree=baseline.TREE, h01=ref, trials=trials,
                    calls=calls, tokens=tokens, seconds=seconds, free_seconds=free,
                    total_calls=total, total_seconds=duration, start=millis(),
                    scoring="prespecified synthetic observations; missing answers remain unscored",
                    python=platform.python_version(), host_kernel=platform.release())
    if mode == "plan":
        print(canonical(manifest))
        return 0
    require(args.out and not args.out.exists() and not args.out.is_symlink(), "new_output_path")
    require(not git("status", "--porcelain") and git("rev-parse", h00) == h00,
            "clean_h01_checkout_required")
    git("merge-base", "--is-ancestor", h00, ref)
    model = "offline-h01"
    if live:
        args.weights = args.weights.resolve(strict=True)
        args.venv = args.venv.resolve(strict=True)
        require(args.weights.is_file() and args.weights.suffix == ".gguf"
                and args.venv.is_dir() and (args.venv / "pyvenv.cfg").is_file()
                and (args.venv / "bin/python").resolve().is_relative_to("/usr/bin"),
                "dedicated_venv_required")
        require(digest(args.weights) == args.weights_sha256, "model_digest")
        model = "gguf-"+args.weights_sha256[:24]
        manifest.update(weights_sha256=args.weights_sha256, model=model, n_ctx=32768, threads=2,
                        temperature=.6, top_p=.9, gpu_layers=0, seed_rule="environment seed + call number - 1")
    else:
        manifest.update(model=model)
    out = args.out.absolute()
    out.mkdir(mode=0o700)
    def save(filename, body):
        write_private(out / filename, (json.dumps(body, indent=2, ensure_ascii=False)+"\n").encode())
    save("manifest.json", manifest)
    records = []
    deadline = time.monotonic()+duration
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        snapshot(root / "h00", h00)
        snapshot(root / "h01", ref)
        cmd = isolation(root, args.weights, args.venv)
        for task in trials:
            limit = min(deadline-time.monotonic(), seconds)
            if limit <= 0:
                break
            spec = dict(task, mode=mode, model=model, tokens=tokens, calls=calls, seconds=seconds,
                        free_seconds=free, authorize_local=live)
            outcome = execute(cmd, spec, limit)
            for k in ("case", "seed", "history", "arm"):
                outcome[k] = task[k]
            if outcome.get("world_hash") not in (task["world_hash"], None):
                raise Fault("world_changed")
            save(task["tag"]+".json", outcome)
            records.append(outcome)
            print(task["tag"], "ok" if outcome["ok"] else "failed",
                  f"{outcome['observer_elapsed']}s", flush=True)
            if any(f["reason"] == "namespace_error" for f in outcome.get("failures", [])):
                break
    result = summarize(records, manifest)
    result["ended"] = millis()
    save("summary.json", result)
    print(canonical({k: result[k] for k in ("mode", "behavior_experiment", "planned",
                                            "attempted", "completed")}))
    return 0 if result["completed"] == len(trials) else 3


def cli():
    try:
        return run(sys.argv[1:])
    except Rejected as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (Fault, OSError, subprocess.SubprocessError) as exc:
        print(str(exc) if isinstance(exc, Fault) else type(exc).__name__, file=sys.stderr)
        return 3
