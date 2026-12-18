"""Fresh native identity, actual dispatcher, actual shellm. No bridge or installer."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

BASE = Path(__file__).resolve().parents[1]
UPSTREAM = "5948e8eb9f56a50a0db58ffb427a06090552fd47"


def until(check, timeout=30, label="condition"):
    limit = time.monotonic() + timeout
    while time.monotonic() < limit:
        result = check()
        if result:
            return result
        time.sleep(0.1)
    raise AssertionError(f"timeout waiting for {label}")


class Native:
    """An empty native identity in a new directory, never derived from a live HOME."""

    def __init__(self, path, repo=None):
        self.home = Path(path).resolve()
        self.repo = Path(repo or BASE.parents[1]).resolve()
        self.name = "testfish"
        self.id = self.home / "ids" / self.name
        self.work = self.id / "workdir"
        self.capture = self.home / "requests"
        self.run = self.id / "run"
        self.running = False
        for d in (self.capture, self.home / "tmp"):
            d.mkdir(mode=0o700, parents=True)
        self.env = dict(
            HOME=str(self.home), TMPDIR=str(self.home / "tmp"),
            PATH=f"{self.repo}/bin:{self.repo}/tools:/usr/local/bin:/usr/bin:/bin",
            SHELL="/bin/bash", LANG="C.UTF-8", TZ="UTC", USER="research",
            IDENTITY_DIR=str(self.id.parent), HEADLONG_HOME=str(self.home / ".headlong"),
            LLM_PROVIDER="adapter", LLM_ADAPTER=str(BASE / "tests/fake_provider.py"),
            SHELLM_MODEL="offline-h01", SHELLM_THINKER_ENV="local", SHELLM_ENV="local",
            SHELLM_MAX_ITERATIONS="4", SHELLM_MAX_EXEC_TIME="15", LLM_MAX_TIME="15",
            OFFLINE_CAPTURE=str(self.capture))
        self.call("identity", "new", self.name)
        info = dict(line.split("=", 1) for line in (self.id / "info.txt").read_text().splitlines())
        self.root = info["root_trajectory"]
        chatrc = self.id / "chat/.chatrc"
        chatrc.parent.mkdir(exist_ok=True)
        chatrc.write_text(f"default_send_from={self.name}\n")
        self.work.mkdir(exist_ok=True)
        self.env.update(IDENTITY_NAME=self.name, IDENTITY_DIR=str(self.id), CHATRC=str(chatrc),
                        TRAJ_DIR=str(self.id / "trajectories"), TRAJ_ID=self.root,
                        ROOT_TRAJ_ID=self.root, MEM_DIR=str(self.id / "memories"),
                        THINKERS_DIR=str(self.id / "thinkers"), SKILLS_DIR=str(self.id / "skills"),
                        SKILLS_KERNEL_DIR=str(self.id / "kernel"))
        self.log = Path(self.call("traj", "path").stdout.strip())

    def call(self, *args, data="", check=True, timeout=40):
        result = subprocess.run(args, env=self.env, cwd=self.home, text=True, input=data,
                                capture_output=True, timeout=timeout)
        if check and result.returncode:
            raise AssertionError(f"{args[0]} rc={result.returncode} {result.stderr[-600:]}")
        return result

    def append(self, kind, **fields):
        return self.call("traj", "append", data=json.dumps(dict(type=kind, **fields))).stdout.strip()

    def rows(self, kind=None):
        with self.log.open() as f:
            rows = [json.loads(line) for line in f if line.endswith("\n")]
        return [r for r in rows if not kind or r["type"] == kind]

    def requests(self, role="monolith"):
        return [json.loads(f.read_text()) for f in sorted(self.capture.glob(f"*-{role}.json"))]

    def start(self):
        self.call("thinkers", "start")
        self.running = True
        until(lambda: (self.run / "dispatcher.pid").exists(), label="dispatcher")
        # tail -n 0 -F only follows new input after it has opened the file.
        time.sleep(1.1)

    def stop(self):
        if self.running:
            self.call("thinkers", "stop", "--force")
            until(lambda: not (self.run / "dispatcher.token").exists(), label="stopped dispatcher")
            self.running = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def fixed_script(repo, home):
    with Native(home, repo) as n:
        n.start()
        start = time.monotonic()
        n.call("chat", "send", "--from", "visitor", "--to", n.name, data="Local test message.")
        until(lambda: len(n.rows("message")) == 2, label="responder reply")
        reply = time.monotonic() - start
        state = n.run / "monolith_backoff_state.json"
        until(lambda: state.exists() and json.loads(state.read_text())["level"] >= 1
              and (n.run / "monolith.wake_at").exists(), 75, "native idle backoff")
        elapsed = time.monotonic() - start
        n.stop()
        log = n.rows()
        assert len(n.rows("message")) == 2
        assert n.rows("message")[1].get("reply_to") == n.rows("message")[0]["step_id"]
        assert not n.rows("error") and not n.rows("delivery")
        assert n.rows("shell-output") and all(r["exit"] == 0 for r in n.rows("shell-output"))
        assert len(n.requests()) == len(n.rows("shellm-run")) == len(n.rows("idle"))
        assert all("pisces.h01" not in json.dumps(r) for r in log)
        return {
            "sha": n.call("git", "-C", str(repo), "rev-parse", "HEAD").stdout.strip(),
            "model": n.env["SHELLM_MODEL"], "reply_s": round(reply, 3),
            "elapsed_s": round(elapsed, 3), "steps": len(log),
            "types": dict(Counter(r["type"] for r in log)),
            "calls": dict(Counter(p.stem.split("-", 1)[1] for p in n.capture.glob("*.json"))),
            "wakes": [r["wake"] for r in n.rows("shellm-run")],
            "decision": [r.get("decision") for r in n.rows("observation")],
            "index": [{"id": r["step_id"], "type": r["type"]} for r in log]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = fixed_script(args.repo.resolve(), work)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "index"}))
