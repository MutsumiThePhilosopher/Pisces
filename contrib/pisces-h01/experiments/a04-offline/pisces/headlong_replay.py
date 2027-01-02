"""Bounded Step 0 replay on the pinned Headlong dispatcher."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep, time
from uuid import uuid4

from .evidence import _json
from .headlong_contract import VERSION
from .scenario import MONDAY, WEDNESDAY, FRIDAY, SUBJECT, _revision
from .storage import database, encode, sqlite_runtime


PIN = "5948e8eb9f56a50a0db58ffb427a06090552fd47"
SOURCE = "Pisces A04 offline Headlong replay"
TOOLS = ("thinkers", "traj", "context", "llm")


class HeadlongReplay:
    def __init__(self, output, *, cognition=False, wake_mechanisms=None, experience_replay=False,
                 quiet_replay=False, recovery_replay=False):
        self.root = Path(__file__).resolve().parents[1]
        self.output = output.resolve()
        self.identity = self.output / "identity"
        self.run = self.identity / "run"
        self.data = self.identity / "pisces-data"
        self.tdir = self.identity / "trajectories"
        self.cwd = self.identity / "work"
        self.bin = self.output / "bin"
        self.tools = self.root / ".pisces" / "headlong" / "tools"
        self.upstream = self.tools.parent / "upstream"
        self.trace = None
        self.started = False
        self.output.mkdir(parents=True, exist_ok=False)
        for directory in (self.bin, self.cwd, self.tdir, self.identity / "home", self.identity / "tmp"):
            directory.mkdir(parents=True)
        self._make_profile()
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "HOME": str(self.identity / "home"), "HEADLONG_HOME": str(self.identity / "home"),
            "TMPDIR": str(self.identity / "tmp"), "IDENTITY_DIR": str(self.identity), "IDENTITY_NAME": "pisces-fixture",
            "TRAJ_DIR": str(self.tdir), "THINKERS_DIR": str(self.identity / "thinkers"),
            "PISCES_HEADLONG_DATA": str(self.data), "PISCES_PYTHON": sys.executable,
            "PISCES_HEADLONG_RULE_WAKE": "1" if cognition else "0",
            "PISCES_HEADLONG_WAKE_MECHANISMS": encode(wake_mechanisms or {}),
            "PISCES_HEADLONG_EXPERIENCE_REPLAY": "1" if experience_replay else "0",
            "PISCES_HEADLONG_RECOVERY_REPLAY": "1" if recovery_replay else "0",
            "THINKERS_MAX_CONCURRENT": "1", "PYTHONPATH": str(self.root), "PYTHONDONTWRITEBYTECODE": "1",
        }
        if quiet_replay:
            self.env["PISCES_HEADLONG_QUIET_TARGET"] = str(self.run / "pisces.wake_at")
        if shutil.which("shellm", path=self.env["PATH"]):
            raise RuntimeError("the isolated profile contains an executable shellm")
        result = self._call("traj", "new", "--slug", "pisces-fixture")
        self.env["TRAJ_ID"] = result.stdout.splitlines()[0]
        self.trace, = self.tdir.rglob("trajectory.jsonl")

    def _make_profile(self):
        git = ["git", "-c", f"safe.directory={self.upstream}", "-C", str(self.upstream)]
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=10).strip()
        if revision != PIN:
            raise RuntimeError(f"unexpected Headlong source {revision}")
        for tool in TOOLS:
            content = subprocess.check_output([*git, "show", f"{PIN}:bin/{tool}"], timeout=10)
            destination = self.bin / tool
            destination.write_bytes(content)
            destination.chmod(0o700)
        jq = self.tools / "jq"
        with jq.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != (
                "020468de7539ce70ef1bceaf7cde2e8c4f2ca6c3afb84642aabc5c97d9fc2a0d"
            ):
                raise RuntimeError("Linux jq does not match the verified release")
        jq_path = self.bin / "jq"
        shutil.copyfile(jq, jq_path)
        jq_path.chmod(0o700)
        first = self.identity / "thinkers" / "pisces"
        first.mkdir(parents=True)
        entry = first / "step"
        entry.write_text('#!/usr/bin/env bash\nset -eu\nexec "$PISCES_PYTHON" -B -m pisces.headlong_step\n',
                         encoding="utf-8")
        entry.chmod(0o700)
        spec = {"types": ["pisces-input", "monolith-wake"], "trigger_self": False, "watchdog_secs": 0}
        (first / "subscriptions.jsonl").write_text(encode(spec) + "\n", encoding="utf-8")

    def _call(self, tool, *args, data=None, timeout=15):
        result = subprocess.run([str(self.bin / tool), *args], cwd=self.cwd, env=self.env, input=data,
                                capture_output=True, text=True, encoding="utf-8", check=False, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"{tool} exited {result.returncode}: {result.stderr.strip()[-900:]}")
        return result

    def _read(self):
        rows = self.trace.read_text(encoding="utf-8").splitlines()
        result = []
        for index, row in enumerate(rows):
            try:
                result.append(json.loads(row))
            except ValueError:
                if index != len(rows) - 1:
                    raise
        return result

    def _wait(self, predicate, description, timeout=14):
        end = monotonic() + timeout
        while monotonic() < end:
            for row in self._read():
                if predicate(row):
                    return row
            sleep(0.1)
        raise RuntimeError(f"no {description}; inspect {self.run / 'logs'}")

    def start(self):
        old_ready = {row.get("step_id") for row in self._read() if row.get("status") == "ready"}
        self.started = True
        self._call("thinkers", "start", "--no-self-trigger", "pisces")
        return self._wait(lambda row: row.get("status") == "ready" and row.get("step_id") not in old_ready,
                          "Headlong thinker readiness")

    def stop(self):
        if not self.started:
            return
        self._call("thinkers", "stop", "pisces", "--force")
        self.started = False

    def inject(self, op, *, stop_at_fault=False, contract_version=VERSION, **packet):
        command_id = uuid4().hex
        frame = {"type": "pisces-input", "source": "pisces-fixture", "scope": "synthetic",
                 "contract_version": contract_version, "command_id": command_id,
                 "content": f"local fixture: {op}", "packet": {"op": op, **packet}}
        self._call("traj", "append", data=encode(frame))
        valid = ("fault-armed", "rejected") if stop_at_fault else ("done", "rejected")
        return self._wait(lambda row: row.get("command_id") == command_id and row.get("status") in valid, op)

    def schedule_wake(self, delay=2):
        target = self.run / "pisces.wake_at"
        staged = target.with_suffix(".staged")
        staged.write_text(str(int(time()) + delay), encoding="ascii")
        staged.replace(target)

    def timer(self):
        old = {row.get("step_id") for row in self._read() if row.get("status") == "woke"}
        self.schedule_wake()
        return self._wait(lambda row: row.get("status") == "woke" and row.get("step_id") not in old,
                          "native scheduled wake")

    def context(self):
        result = self._call("context", "--head", "0", "--tail", "12", "--max-bytes", "12000")
        return json.loads(result.stdout)

    def effect_counts(self):
        with closing(database(self.data / "control.sqlite3")) as control, closing(
                database(self.data / "runtime.sqlite3")) as runtime:
            effects = [dict(row) for row in control.execute("SELECT action_id,subject,revision FROM effects ORDER BY ordinal")]
            receipts = runtime.execute("SELECT count(*) FROM inbox WHERE source='_executor'").fetchone()[0]
            return {"effects": effects, "receipts": receipts}

    def await_unreceived_effect(self):
        end = monotonic() + 10
        while monotonic() < end:
            counts = self.effect_counts()
            if counts["effects"]:
                return counts
            sleep(0.1)
        raise RuntimeError("fault injection did not reach the committed effect")


def _result(row):
    if row["status"] != "done":
        raise RuntimeError(f"fixture ingress was rejected: {row.get('error')}")
    return row["result"]


def run_replay(output):
    if os.name != "posix":
        raise RuntimeError("run the pinned dispatcher in WSL Debian")
    sqlite = sqlite_runtime()
    if not sqlite["wal_reset_fixed"]:
        raise RuntimeError("Headlong replay needs the project's patched Linux SQLite")
    replay = HeadlongReplay(output)
    checks = {}

    try:
        first = replay.start()
        truly_single = (replay.run / "active_thinkers").read_text(encoding="utf-8").splitlines() == ["pisces"]
        checks["only_selected_thinker"] = truly_single
        _result(replay.inject("event", at=MONDAY, event=_revision(1, "Wednesday", WEDNESDAY, occurred=MONDAY)))
        ticket = _result(replay.inject("ticket", subject=SUBJECT))
        _result(replay.inject("event", at=MONDAY + 2, event=_revision(2, "Friday", FRIDAY, occurred=MONDAY + 2)))
        _result(replay.inject("event", event={**_revision(1, "Friday", FRIDAY, occurred=MONDAY + 2),
                                            "source": "simulated-other", "subject_ref": "withdrawn-reminder",
                                            "event_id": "other-1"}))
        replay.stop()
        reopened = replay.start()
        checks["dispatcher_restarted_on_same_trajectory"] = first["boot"] != reopened["boot"] and reopened["cursor"] == 3

        wednesday = _result(replay.inject("run_due", at=WEDNESDAY + 1))
        snapshot = _result(replay.inject("snapshot"))
        checks["friday_survives_no_wednesday_effect"] = (
            wednesday["actions"] == [] and snapshot["objects"][SUBJECT]["rev"] == 2
            and snapshot["objects"][SUBJECT]["schedule"]["due_at"] == FRIDAY
        )
        late = _result(replay.inject("reply", ticket=ticket["ticket"], text="Wednesday"))
        duplicate = _result(replay.inject("reply", ticket=ticket["ticket"], text="Wednesday"))
        checks["late_reply_dropped_and_deduplicated"] = late["outcome"] == "stale" and duplicate["outcome"] == "duplicate"
        _result(replay.inject("event", event={
            "source": "simulated-other", "seq": 2, "event_id": "other-withdrawal", "kind": "withdraw",
            "subject_ref": "withdrawn-reminder", "occurred_at": WEDNESDAY + 1,
        }))
        wake = replay.timer()
        checks["native_timer_wakes_single_thinker"] = wake.get("trigger") == "monolith-wake" and wake.get("action") == "rest"

        critical = replay.inject("run_due", at=FRIDAY, subject=SUBJECT, expected_rev=2, fault="after-effect", stop_at_fault=True)
        before = replay.await_unreceived_effect()
        replay.stop()
        replay.start()
        after = _result(replay.inject("run_due"))
        final = replay.effect_counts()
        expected = [{"action_id": critical["action_id"], "subject": SUBJECT, "revision": 2}]
        checks["committed_effect_survives_crash_once"] = (
            before == {"effects": expected, "receipts": 0} and final == {"effects": expected, "receipts": 1}
            and len(after["actions"]) == 1 and after["actions"][0]["action_id"] == critical["action_id"]
        )
        checks["withdrawn_reminder_never_fires"] = all(effect["subject"] != "withdrawn-reminder" for effect in final["effects"])
        context = replay.context()
        checks["native_context_projects_trajectory"] = isinstance(context, list) and bool(context)
        _json(replay.output / "context.json", context)
        _json(replay.output / "receipts.json", {"before_fault_recovery": before, "after_fault_recovery": final})
    finally:
        replay.stop()

    summary = {"passed": all(checks.values()), "checks": checks, "headlong_commit": PIN, "source": SOURCE,
               "scope": "step_0_synthetic_model_free", "sqlite": sqlite, "trajectory": str(replay.trace.relative_to(replay.output)),
               "failure_example": {"old_answer": "Wednesday", "expected": "Friday", "outcome": late["outcome"]}}
    _json(replay.output / "summary.json", summary)
    return summary
