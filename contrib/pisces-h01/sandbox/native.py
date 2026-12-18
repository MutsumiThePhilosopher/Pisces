"""Fresh native identity, actual dispatcher, actual shellm. No bridge or installer."""
import json
from pathlib import Path
import subprocess
import time

from .baseline import UPSTREAM

BASE = Path(__file__).resolve().parents[1]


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

    def __init__(self, path, repo=None, *, resume=False, personal=False):
        self.home = Path(path).resolve()
        self.repo = Path(repo or BASE.parents[1]).resolve()
        self.name = "pisces" if personal else "testfish"
        self.id = self.home / "ids" / self.name
        self.work = self.id / "workdir"
        self.capture = self.home / "requests"
        self.run = self.id / "run"
        self.running = False
        self.lab_fds = ()
        for d in (self.capture, self.home / "tmp"):
            if resume:
                if d.resolve(strict=True) != d or not d.is_dir():
                    raise ValueError("lab_layout")
            else:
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
        if not resume:
            self.call("identity", "new", self.name)
        info = dict(line.split("=", 1) for line in (self.id / "info.txt").read_text().splitlines())
        self.root = info["root_trajectory"]
        chatrc = self.id / "chat/.chatrc"
        if not resume:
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
        result = subprocess.run(args, env=self.env, cwd=self.home, text=True, input=data, pass_fds=self.lab_fds,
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

    def drain_steps(self, seconds=18, *, wait=None, timeout=30):
        """Stop routing. The stock stop command detaches its reaper, so
        wait for the ledger of active steps before taking a final snapshot.
        """
        def finished():
            return not any((self.run / name).exists() for name in ("dispatcher.token", "step_pids"))
        if self.running:
            self.call("thinkers", "stop", "--drain-timeout", str(seconds), timeout=timeout)
            if wait is None:
                until(finished, timeout=seconds+5, label="native step drain")
            else:
                wait(finished, "drain_timeout")
            self.running = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
