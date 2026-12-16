#!/usr/bin/env python3
"""Launch the Pisces-only Headlong profile and serve its isolated workbench."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import socketserver
import sqlite3
import subprocess
import sys
import time

from attention import ATTENTION_MODES, EPISODE_MODES, changed_winner, decision_view, next_idle_review
from file_confirmations import FileConfirmations
from file_workbench import FILE_MODES, FileGateway
from concern import enable_reviews, from_ledger, review_once, review_plan, topic_control
import idle_study
import forecast_inquiry
import acquisition
import autobiography
import journal
import continuity
from ledger import IDENTITY, Ledger, encode
from prediction import POLICIES, PREDICTORS
from projection import AuditProjection
from shadow_store import ShadowStore
from study_reserve import StudyLimits
from timing import TIMING_MODES

PROFILE = Path(__file__).resolve().parent
BIN = PROFILE.parents[1] / "bin"
MAX_REQUEST = 65536
# Full-resolution sensor records only. Ordinary requests keep the smaller cap.
MAX_SENSOR = 9*1024*1024+16384


@dataclass(frozen=True)
class RunOptions:
    model: str = "n02"
    replay: bool = False
    predictor: str = "table"
    policy: str = "baseline"
    attention: str = "fixed"
    timing: str = "fixed"
    interrupt: str = "settlement"
    file_workbench: str | None = None
    file_budget: int | None = None
    file_confirmations: bool = False
    projection: str = "sync"
    shadow_groups: dict | None = None
    shadow_subject_budget: bool = False
    idle_study: bool = False
    idle_choice: bool = False
    follow_review: bool = False
    study_reserve_mib: int | None = None
    study_memory_mib: int | None = None
    autobiography: bool = False
    assets: Path | None = None
    effort: float = 480.
    accelerator: Path | None = None
    middle_service: Path | None = None
    device: str = "cpu"
    bridge: Path | None = None
    desktop_pointer: bool = False
    desktop_input: bool = False
    tokens: int = 448
    thinking_tokens: int = 0
    runtime_live: bool = False


@dataclass
class Deliberation:
    ticket: str
    snapshot: dict
    replaced_by: str | None = None
    last_poll: int | None = None

    def relates_to(self, event):
        target = self.snapshot["target"]
        if not target:
            return event["kind"] == "expectation"
        if target["subject"] != event["subject"]:
            return False
        if event["kind"] == "grant":
            return event["value"]["action"] in self.snapshot["options"]
        return event["kind"] in {"expectation", "confirmation", "health"}


def command(args, *, env, data=None, cwd=None, pass_fds=()):
    return subprocess.run(args, env=env, cwd=cwd, input=data, capture_output=True, text=True, check=True,
                          timeout=25, pass_fds=pass_fds).stdout


def request(path, message, *, timeout=35):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        with client.makefile("rwb") as stream:
            stream.write((encode(message) + "\n").encode())
            stream.flush()
            result = json.loads(stream.readline())
    if "error" in result:
        raise ValueError(result["error"])
    return result["result"]


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(2)
        try:
            bound = MAX_SENSOR if self.server.controller.brain is not None else MAX_REQUEST
            data = self.rfile.readline(bound + 1)
            if len(data) > bound or not data.endswith(b"\n"):
                raise ValueError("invalid request size or framing")
            message = json.loads(data)
            if len(data)>MAX_REQUEST and (not isinstance(message,dict) or message.get("command")!="sense"):
                raise ValueError("large input is reserved for the sensor")
            result = self.server.controller.handle(message)
            reply = {"result": result}
        except sqlite3.Error as error:
            reply = {"error": f"{getattr(error, 'sqlite_errorname', 'SQLITE_ERROR')}: {error}"}
        except (TypeError, ValueError, KeyError, IndexError, OverflowError, OSError, subprocess.SubprocessError) as error:
            reply = {"error": str(error)}
        try:
            self.wfile.write((encode(reply) + "\n").encode())
        except OSError:
            pass


class Controller:
    brain = None

    def __init__(self, state, options):
        self.state = state
        self.stop = False
        self.alarm = state / "run" / "pisces.wake_at"
        self.options = options
        self.brain = None
        paths = None
        if options.model not in ("n02","script","local-language"):
            raise ValueError("unknown controller")
        if options.model=="n02":
            if (options.replay or options.file_workbench or options.file_confirmations or
                    options.shadow_groups or options.idle_choice or options.idle_study or options.follow_review):
                raise ValueError("separate legacy tools require an explicit replay profile")
            from n01.ordinary import configure
            paths = configure(state,options.assets)
            from n01.release import preflight
            self.publication = preflight(state,options,paths[1])
        elif (state/"neural.json").exists() or (state/"history.bin").exists():
            raise ValueError("this state uses the N02 controller, old replay models require a separate state")
        self.reserve = None
        if options.study_reserve_mib is not None or options.study_memory_mib is not None:
            self.reserve = StudyLimits(state, options.study_reserve_mib, options.study_memory_mib)
            self.reserve.poll()
        self.continuity = None
        self.pending = None
        traj_dir = state / "trajectories"
        isolated_home = state / "isolated-home"
        for path in (traj_dir, isolated_home, state / "run"):
            path.mkdir(exist_ok=True)
        self.env = {
            "PATH": f"{BIN}:{os.defpath}", "LANG": "C.UTF-8",
            "HOME": str(isolated_home), "HEADLONG_HOME": str(isolated_home),
            "TRAJ_DIR": str(traj_dir), "IDENTITY_DIR": str(state), "IDENTITY_NAME": IDENTITY,
            "THINKERS_DIR": str(PROFILE / "thinkers"), "THINKERS_MAX_CONCURRENT": "1",
            "PISCES_PYTHON": sys.executable, "PISCES_MODEL": options.model, "PISCES_INTERRUPT": options.interrupt,
        }
        pointer = state / "trajectory.id"
        if not pointer.exists():
            traj_id = command([BIN / "traj", "new", "--traj_dir", traj_dir, "--slug", IDENTITY], env=self.env).splitlines()[0]
            temporary = pointer.with_suffix(".tmp")
            temporary.write_text(traj_id + "\n")
            temporary.replace(pointer)
        self.env["TRAJ_ID"] = pointer.read_text().strip()
        self.ledger = Ledger(state / "control.sqlite3", replay=options.replay, predictor=options.predictor,
                             policy=options.policy, attention=options.attention, timing=options.timing)
        self.ledger.idle_choice = options.idle_choice
        self.ledger.idle_study = options.idle_study
        self.ledger.follow_review = options.follow_review
        if options.follow_review:
            enable_reviews(self.ledger.db)
        self.ledger.study_reserve = self.reserve
        self.gateway = FileGateway.open(self.ledger, state, options.file_workbench, options.file_budget)
        self.ledger.file_confirmations = FileConfirmations.open(self.ledger, state, options.file_confirmations)
        self.shadow = None
        if options.shadow_groups is not None:
            self.shadow = ShadowStore(self.ledger, options.shadow_groups, subject_budget=options.shadow_subject_budget)
        self.projector = None
        self.projected = 0
        self.audit_lock = state / "audit-projection.lock"
        trace = command([BIN / "traj", "path"], env=self.env).strip()
        with self.audit_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with open(trace, encoding="utf-8") as log:
                for line in log:
                    row = json.loads(line)
                    if row.get("source") == "pisces-ledger":
                        self.projected = row["audit_seq"]
        if paths is not None:
            from n01.ordinary import Brain
            self.brain = Brain(self,paths)

    def dispatch(self, *args):
        command([BIN / "thinkers", *args], env=self.env)

    def settle(self, candidate, now):
        early = self.options.interrupt == "early"
        if early and self.ledger.replay:
            previous = self.ledger.receipt(candidate)
            if previous is not None:
                return previous
        result = self.ledger.settle(candidate, now)
        if early and self.pending is not None and self.pending.replaced_by is None:
            snapshot = self.pending.snapshot
            target = snapshot["target"]
            if (result["status"] == "unknown" and target and "continue" in snapshot["options"]
                    and result.get("effect_key") == FileGateway.key(target["subject"], target["id"])):
                # An open signout blocks this option even when the effect is unconfirmed.
                self.pending.replaced_by = "file_unknown:" + candidate
            elif (result["status"] == "applied" and result["action"] in {"check", "continue"}
                  and target and target["subject"] == result["subject"] and result["action"] in snapshot["options"]
                  and target["id"] == self.ledger.candidate(candidate)["expectation"]):
                self.pending.replaced_by = "receipt:" + candidate
            elif result["status"] == "applied" and "workspace" in snapshot:
                # Receipt-driven changes can precede the next clock poll.
                current = self.ledger.snapshot(snapshot["trigger"], now)["workspace"]
                if changed_winner(snapshot["workspace"], current):
                    self.pending.replaced_by = "receipt:" + candidate
        if result.get("action") == "check":
            if result["status"] == "applied":
                self.arm(now, soon=True)
            if self.shadow is not None:
                self.shadow.advance()
        elif (self.options.attention == "idle-recall" and result["status"] == "applied"
              and result["action"] in {"reflect", "associate", "rest"}):
            self.arm(now)
        return result

    def append_audit(self, row):
        # The appender inherits the lock so takeover waits for any orphaned final write.
        with self.audit_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            command([BIN / "traj", "append"], env=self.env, pass_fds=(lock.fileno(),), data=encode({
                "type": "pisces-inbox" if row["kind"] in {"event","neural_wake"} else "pisces-audit",
                "source": "pisces-ledger", "audit_seq": row["seq"], "kind": row["kind"],
                "content": row["body"],
            }))

    def project(self, *, wait=False, through=None):
        if self.projector is not None:
            if through is None:
                through = self.ledger.db.execute("SELECT max(seq) FROM audit").fetchone()[0]
            self.projector.schedule(through, wait=wait)
            return
        rows = self.ledger.db.execute("SELECT * FROM audit WHERE seq>? ORDER BY seq", (self.projected,))
        for row in rows:
            self.append_audit(row)
            self.projected = row["seq"]

    def arm(self, now, *, soon=False, snapshot=None):
        reason = None
        deadline = self.ledger.next_deadline(now)
        due = min(deadline or now + 60, now + (1 if soon else 60))
        if self.options.attention == "idle-recall" and not soon:
            view = snapshot or self.ledger.snapshot("timer", now)
            if view["condition"] == "no_appointment":
                review, reason = next_idle_review(view, self.ledger.recall_times(view["notes"], now))
                due = min((instant for instant in (deadline, review) if instant is not None), default=None)
                if deadline is not None and due == deadline:
                    reason = "appointment_review"
        if self.options.follow_review:
            _, follow_due = review_plan(self.ledger.db, now)
            if follow_due is not None and (due is None or follow_due < due):
                due = follow_due
                if reason is not None:
                    reason = "follow_review"
        if reason is not None:
            with self.ledger.db:
                self.ledger.audit("idle_review", at=now, wake_at=due, reason=reason)
        if due is None:
            self.alarm.unlink(missing_ok=True)
            return
        temporary = self.alarm.with_suffix(".tmp")
        temporary.write_text(f"{due}\n")
        temporary.replace(self.alarm)

    def ticket_matches(self, message):
        return self.pending is not None and self.pending.ticket == message.get("ticket")

    def refresh_workspace(self, now, *, polling=False):
        """Deadlines and fading observations can change the winner without an event."""
        pending = self.pending
        if self.options.interrupt != "early" or pending.replaced_by is not None:
            return
        snapshot = pending.snapshot
        previous = snapshot.get("workspace")
        if not previous or now == snapshot["now"] or (polling and pending.last_poll == now):
            return
        current = self.ledger.snapshot(snapshot["trigger"], now)["workspace"]
        if changed_winner(previous, current):
            pending.replaced_by = "workspace_clock"
        pending.last_poll = now

    def record_cancel(self, now):
        with self.ledger.db:
            self.ledger.audit("deliberation_cancelled", epoch=self.ledger.epoch, event=self.pending.replaced_by,
                              trigger=self.pending.snapshot["trigger"])
        self.pending = None
        self.arm(now, soon=True)
        return {"status": "cancelled"}

    def handle(self, message):
        if not isinstance(message, dict):
            raise ValueError("request must be an object")
        now = int(time.time())
        if self.brain is not None and message.get("command") in {
                "snapshot","propose","ticket_status","cancelled","model_error","settle"}:
            raise ValueError("this neural state cannot consume a replay decision")
        match message.get("command"):
            case "pause" | "resume":
                if self.brain is None:
                    raise ValueError("neural control required")
                result = self.brain.control_state(message["command"]=="pause")
            case "sense":
                if self.brain is None:
                    raise ValueError("sensory input requires an active neural owner")
                if message.get("for_owner",self.brain.epoch)!=self.brain.epoch:
                    return {"status":"different_owner"}
                result = self.brain.ingest(message.get("stream"),message.get("packet"),message.get("recorded"),
                                           relay_at=message.get("relay_at"))
            case "consider":
                if self.brain is None:
                    raise ValueError("the neural owner is not running")
                result = self.brain.wake(message.get("trigger"))
            case "journal":
                return journal.entry(self.ledger, message.get("subject"), now)
            case "event" | "remember" | "withdraw-note":
                editing = message["command"] != "event"
                event = journal.edit(self.ledger, message, now) if editing else message.get("event")
                result = self.ledger.ingest(event, received_at=now)
                if self.brain is not None and result["status"]=="applied":
                    self.brain.changed(event)
                if editing:
                    result.update(version=event["version"], id=event["id"])
                if (self.options.interrupt == "early" and result["status"] == "applied" and self.pending
                        and self.pending.replaced_by is None):
                    snapshot = self.pending.snapshot
                    previous = snapshot.get("workspace")
                    replace = self.pending.relates_to(event)
                    if not replace and previous:
                        current = self.ledger.snapshot(snapshot["trigger"], now)
                        replace = changed_winner(previous, current["workspace"])
                    elif not replace and event["kind"] in ("expectation", "grant", "health"):
                        # An unrelated subject can become the first actionable
                        # appointment. Keep the ledger's ordering and permissions.
                        current = self.ledger.snapshot(snapshot["trigger"], now)
                        replace = (current["target"] != snapshot["target"]
                                   and current["target"] is not None
                                   and current["target"]["subject"] == event["subject"]
                                   and any(a in current["options"] for a in ("check", "continue")))
                    if replace:
                        self.pending.replaced_by = event["id"]
            case "episodes" | "how-known":
                if not self.options.autobiography:
                    raise ValueError("autobiography is disabled")
                if message["command"] == "how-known":
                    return acquisition.explain(self.ledger, message.get("subject"), now)
                result = {"episodes": list(autobiography.episodes(self.ledger))}
                if self.options.follow_review:
                    result["follow_episodes"] = autobiography.follow_episodes(self.ledger, now)
                return result
            case "topic":
                result = topic_control(self.ledger, message, now)
                if self.options.follow_review and message.get("operation", "show") != "show":
                    self.arm(now, soon=True)
            case "follow-up":
                return from_ledger(self.ledger.db, now, message.get("strategy", "adaptive"))
            case "status":
                result = self.ledger.status()
                result["model"] = self.options.model
                if self.brain is not None:
                    result["neural"] = self.brain.status()
                result["continuity"] = self.continuity
                if self.options.follow_review:
                    result["local_review_count"] = self.ledger.db.execute("SELECT count(*) FROM local_reviews").fetchone()[0]
                if self.options.idle_study or self.options.idle_choice:
                    if self.reserve is not None:
                        result.update(self.reserve.status())
                    result["forecast_inquiries"] = forecast_inquiry.history(self.ledger)
                    result["studies"] = idle_study.recent(self.ledger)
                    result["study_followups"] = idle_study.progress(self.ledger)
                if self.shadow is not None:
                    result["shadow"] = self.shadow.status()
                if self.projector is not None:
                    result["projection"] = self.projector.status(self.ledger.db.execute("SELECT max(seq) FROM audit").fetchone()[0])
            case "upgrade":
                if self.brain is None or self.brain.paused():
                    raise ValueError("upgrade requires a running neural controller")
                from n01.live_relay import migration_marker
                migration_marker(self.state,self.brain.epoch)
                self.stop = True
                return {"status":"stopping","upgrade":self.brain.epoch}
            case "stop":
                self.stop = True
                return {"status": "stopping"}
            case "pause-file" | "resume-file" | "reconcile-file":
                if self.gateway is None:
                    raise ValueError("this state has no file workbench")
                if message["command"] == "reconcile-file":
                    result = {"outcomes": self.gateway.recover(now)}
                else:
                    result = self.gateway.pause(now, message["command"] == "pause-file")
                    if not result["paused"]:
                        self.arm(now, soon=True)
            case "snapshot":
                trigger = message.get("trigger")
                if trigger not in {"startup", "timer", "inbox"}:
                    raise ValueError("invalid wake source")
                if self.options.follow_review:
                    review_once(self.ledger, now, trigger)
                self.pending = Deliberation(secrets.token_hex(16), self.ledger.snapshot(trigger, now))
                view = self.pending.snapshot
                self.ledger.offer_idle(view, now, remember=self.options.autobiography)
                result = {"ticket": self.pending.ticket, "snapshot": decision_view(self.pending.snapshot)}
                self.arm(now, snapshot=self.pending.snapshot)
            case "ticket_status":
                if not self.ticket_matches(message):
                    return {"active": False}
                self.refresh_workspace(now, polling=True)
                return {"active": self.pending.replaced_by is None}
            case "cancelled":
                if not self.ticket_matches(message) or self.pending.replaced_by is None:
                    raise ValueError("deliberation has no recorded replacement")
                result = self.record_cancel(now)
            case "propose":
                decision = message.get("decision")
                if not self.ticket_matches(message):
                    raise ValueError("invalid or already consumed deliberation ticket")
                self.refresh_workspace(now)
                if self.pending.replaced_by is not None:
                    result = self.record_cancel(now)
                    self.project()
                    return result
                snapshot = self.pending.snapshot
                if (not isinstance(decision, dict) or decision.keys() != {"action", "model", "reason"}
                        or decision["action"] not in snapshot["options"]
                        or decision["model"] != self.env["PISCES_MODEL"]
                        or not isinstance(decision["reason"], str) or len(decision["reason"]) > 160):
                    raise ValueError("invalid structured decision")
                workspace = snapshot.get("workspace")
                if workspace and decision["action"] != workspace["broadcast"][0]["action"]:
                    raise ValueError("decision does not consume the winning broadcast")
                result = self.ledger.propose(snapshot, decision, now)
                self.pending = None
                effect = result["action"] in {"check", "continue"}
                # Automatic effects require their prediction in both the ledger and trajectory.
                self.project(wait=effect and not self.ledger.replay)
                if not self.ledger.replay or not effect:
                    if effect:
                        now = int(time.time())
                    self.settle(result["id"], now)
                if workspace:
                    result = {"id": result["id"], "action": result["action"]}
            case "settle":
                if not self.ledger.replay:
                    raise ValueError("manual completion is only available in replay")
                candidate = message.get("candidate")
                if not isinstance(candidate, str):
                    raise ValueError("candidate id must be a string")
                if self.projector is not None:
                    # Later observations can affect authority without delaying this prediction's visibility.
                    prediction = self.ledger.db.execute("""
                        SELECT seq FROM audit WHERE kind='prediction' AND json_extract(body, '$.id')=?
                        ORDER BY seq DESC LIMIT 1
                    """, (candidate,)).fetchone()
                    if prediction is None:
                        raise ValueError("unknown candidate")
                    self.project(wait=True, through=prediction[0])
                    now = int(time.time())
                result = self.settle(candidate, now)
            case "model_error":
                if not self.ticket_matches(message):
                    raise ValueError("invalid deliberation ticket")
                with self.ledger.db:
                    self.ledger.audit("model_error", epoch=self.ledger.epoch, trigger=self.pending.snapshot["trigger"])
                self.pending = None
                result = {"status": "held"}
            case _:
                raise ValueError("unknown command")
        self.project()
        return result


def serve(state, options):
    if sys.platform != "linux":
        raise ValueError("run the profile in Linux or WSL")
    if options.shadow_subject_budget and options.shadow_groups is None:
        raise ValueError("--shadow-subject-budget requires --shadow-enrollment")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise ValueError("state directory must be private to the current user (0700)")
    socket_path = state / "control.sock"
    if len(os.fsencode(socket_path)) >= 108:
        raise ValueError("state directory path is too long for a local socket")
    with (state / "pisces.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("this Pisces state already has a writer") from error
        socket_path.unlink(missing_ok=True)
        controller = Controller(state, options)
        signal.signal(signal.SIGTERM, lambda *_: setattr(controller, "stop", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(controller, "stop", True))
        try:
            if (state / "run" / "dispatcher.pid").exists():
                controller.dispatch("stop", "--force")
            controller.continuity = continuity.resume(controller.ledger, controller.gateway, int(time.time()))
            if controller.shadow is not None:
                controller.shadow.advance()
            if options.projection == "async" or controller.brain is not None:
                controller.projector = AuditProjection(state / "control.sqlite3", controller.projected, controller.append_audit)
            controller.project(wait=True)
            with socketserver.UnixStreamServer(str(socket_path), Handler) as server:
                server.controller = controller
                server.timeout = 0.075 if controller.brain is not None else 0.25
                controller.dispatch("start", "--no-self-trigger", IDENTITY)
                while not controller.stop:
                    server.handle_request()
                    if controller.brain is not None and not controller.stop:
                        controller.brain.pump()
                    if controller.reserve is not None and not controller.stop:
                        controller.reserve.poll()
                    if controller.ledger.cpu is not None:
                        controller.ledger.cpu.poll(int(time.time()))
        finally:
            try:
                controller.dispatch("stop", "--force")
            finally:
                socket_path.unlink(missing_ok=True)
                try:
                    if controller.brain is not None:
                        controller.brain.close()
                        controller.project(wait=True)
                finally:
                    # The writer lease also covers the projector's last append.
                    # Recovery must never race a tail left by a timed-out owner.
                    try:
                        if controller.projector is not None:
                            controller.projector.close()
                    finally:
                        controller.ledger.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    subs = parser.add_subparsers(dest="command", required=True)
    for action in ("check","select","revert","transfer"):
        review = subs.add_parser("n04-"+action,help="inspect or select a stopped N04 release, keeping PAUSE")
        review.add_argument("--candidate",required=True,type=Path)
        review.add_argument("--release-id",required=True)
        review.add_argument("--bridge",type=Path,required=action in ("select","transfer"))
        if action=="transfer":
            review.add_argument("--from-id",required=True)
    run = subs.add_parser("run")
    run.add_argument("--model", choices=("n02","script", "local-language"), default="n02",
                     help="normal N01/N02 owner, or an explicitly selected legacy replay model")
    run.add_argument("--assets",type=Path,help="initial local model directory, retained for this state")
    run.add_argument("--effort",type=int,default=480,help="optional inference wall seconds per run")
    run.add_argument("--device",choices=("cpu","cuda","cuda:0"),default="cpu")
    run.add_argument("--middle-service",type=Path,help="private N04 plan service with local fallback")
    run.add_argument("--accelerator",type=Path,help="optional protected socket for the active generation only")
    run.add_argument("--tokens",type=int,default=448,help="output token allowance per complete proposal")
    run.add_argument("--thinking-tokens",type=int,default=0,
                     help="separate native deliberation allowance for the selected service")
    run.add_argument("--bridge",type=Path,help="private device bridge installed by the operator")
    run.add_argument("--desktop-pointer",action="store_true",
                     help="use graphical viewing and mouse navigation, disabling directory and text shortcuts")
    run.add_argument("--desktop-input",action="store_true",
                     help="use a desktop-only input stream on an explicitly keyboard-enabled bridge")
    run.add_argument("--runtime-live",action="store_true",help="enable current sensor receipts for this process")
    subs.add_parser("pause")
    subs.add_parser("resume")
    subs.add_parser("upgrade",help="stop the owner for a planned upgrade, allowing an opted-in live relay to buffer")
    run.add_argument("--predictor", choices=PREDICTORS, default="table")
    run.add_argument("--policy", choices=POLICIES, default="baseline")
    run.add_argument("--attention", choices=ATTENTION_MODES, default="fixed")
    run.add_argument("--timing", choices=TIMING_MODES, default="fixed")
    run.add_argument("--interrupt", choices=("settlement", "early"), default="settlement")
    run.add_argument("--file-workbench", choices=FILE_MODES)
    run.add_argument("--file-budget", type=int, help="maximum number of file effects to sign out for this state")
    run.add_argument("--file-confirmations", action="store_true", help="enroll this state in the local file confirmation source")
    run.add_argument("--projection", choices=("sync", "async"), default="sync")
    run.add_argument("--shadow-enrollment", type=Path, help="JSON mapping of subjects enrolled in optional shadow updates")
    run.add_argument("--shadow-subject-budget", action="store_true", help="compare an independently bounded residual per enrolled subject")
    run.add_argument("--autobiography", action="store_true")
    subs.add_parser("episodes")
    subs.add_parser("how-known", help="evidence for this appointment's confirmation").add_argument("subject")
    for name in ("journal", "remember", "withdraw-note"):
        item = subs.add_parser(name)
        item.add_argument("subject")
        if name != "journal":
            item.add_argument("--after", required=True, type=int, help="current journal version, initially 0")
        if name == "remember":
            item.description = "Read one local note of up to 400 characters from standard input."
    run.add_argument("--study-memory-mib", type=int, help="pause idle study near a Linux memory reserve")
    run.add_argument("--study-reserve-mib", type=int, help="pause idle study near a disk reserve")
    run.add_argument("--follow-review", action="store_true", help="record one local overdue review per wake")
    run.add_argument("--idle-choice", action="store_true", help="choose between local inquiry, recall and rest")
    run.add_argument("--idle-study", action="store_true", help="offer an explicit metered local research action")
    run.add_argument("--replay", action="store_true", help="hold virtual actions for manual completion")
    topic = subs.add_parser("topic", help="inspect or control one local follow-up topic",
                            description="Local reviews only. Pause is reversible. Revoke closes this scope permanently.")
    topic.add_argument("subject")
    topic.add_argument("topic")
    topic.add_argument("operation", nargs="?", choices=("show", "allow", "pause", "resume", "revoke"), default="show")
    topic.add_argument("--after", type=int, help="current scope version, required for edits")
    follow = subs.add_parser("follow-up")
    follow.add_argument("--strategy", choices=("adaptive", "change-aware"), default="adaptive")
    subs.add_parser("status")
    subs.add_parser("stop")
    subs.add_parser("pause-file")
    subs.add_parser("resume-file")
    subs.add_parser("reconcile-file")
    subs.add_parser("event").add_argument("event_file", type=argparse.FileType(), help="event JSON file, or - for stdin")
    sense = subs.add_parser("sense",help="deliver one private sensor feed from standard input")
    sense.add_argument("--stream",required=True)
    sense.add_argument("--av-assets",type=Path,help="enable AV01 on the private, encrypted live input")
    sense.add_argument("--buffer-upgrade",action="store_true",
                       help="allow a finite RAM queue during an explicitly requested upgrade")
    sense.add_argument("--after-owner",type=int,default=0,help="first deliver only to a newer owner")
    mode = sense.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recorded",action="store_true",help="actual historical input")
    mode.add_argument("--live",action="store_true",help="an explicitly connected current device")
    subs.add_parser("settle").add_argument("candidate")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command.startswith("n04-"):
            from n01 import release
            result = release.inspect(args.state.absolute(),args.candidate.absolute(),args.release_id,
                      bridge=args.bridge,operation=args.command.removeprefix("n04-"),
                      previous=getattr(args,"from_id",None))
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return
        if args.command == "run":
            if args.model=="n02":
                if (not 1<=args.effort<=86400 or not 32<=args.tokens<=1536
                        or not 0<=args.thinking_tokens<=4096):
                    raise ValueError("invalid effort budget")
                if (args.replay or args.attention!="fixed" or args.idle_study or args.idle_choice or
                        args.follow_review or args.policy!="baseline" or args.interrupt!="settlement"):
                    raise ValueError("legacy replay policies require an explicit replay model")
                if args.bridge and not args.runtime_live:
                    raise ValueError("a device bridge requires an explicitly attached runtime")
                if args.desktop_input:
                    args.desktop_pointer = True
                if args.desktop_pointer and not args.bridge:
                    raise ValueError("mouse navigation requires an operator-installed desktop bridge")
            elif args.assets is not None or args.runtime_live or args.bridge or args.accelerator or args.middle_service or args.desktop_pointer or args.desktop_input:
                raise ValueError("assets and device input require the neural profile")
            if args.attention in EPISODE_MODES and not args.idle_choice:
                raise ValueError(f"{args.attention} requires --idle-choice")
            if args.idle_choice and (args.idle_study or args.attention == "idle-recall"):
                raise ValueError("--idle-choice cannot combine with --idle-study or idle-recall")
            if args.study_memory_mib is not None and (not (args.idle_study or args.idle_choice) or args.study_memory_mib < 1):
                raise ValueError("--study-memory-mib needs --idle-study or --idle-choice and a positive MiB value")
            if args.study_reserve_mib is not None and (not (args.idle_study or args.idle_choice) or args.study_reserve_mib < 1):
                raise ValueError("--study-reserve-mib needs --idle-study or --idle-choice and a positive MiB value")
            if args.file_budget is not None and not 0 <= args.file_budget < 2**63:
                raise ValueError("file budget must be a non-negative SQLite integer")
            groups = json.loads(args.shadow_enrollment.read_text(encoding="utf-8")) if args.shadow_enrollment else None
            if args.shadow_enrollment is not None and groups is None:
                raise ValueError("shadow enrollment must map subjects to groups")
            options = RunOptions(model=args.model, replay=args.replay, predictor=args.predictor, policy=args.policy,
                                 assets=args.assets,effort=args.effort,
                                 accelerator=args.accelerator.absolute() if args.accelerator else None,
                                 middle_service=args.middle_service.absolute() if args.middle_service else None,
                                 device=args.device,bridge=args.bridge.absolute() if args.bridge else None,
                                 tokens=args.tokens,thinking_tokens=args.thinking_tokens,
                                 runtime_live=args.runtime_live,desktop_pointer=args.desktop_pointer,
                                 desktop_input=args.desktop_input,
                                 attention=args.attention, timing=args.timing, interrupt=args.interrupt,
                                 file_workbench=args.file_workbench, file_budget=args.file_budget,
                                 file_confirmations=args.file_confirmations, projection=args.projection,
                                 shadow_groups=groups, shadow_subject_budget=args.shadow_subject_budget,
                                 study_memory_mib=args.study_memory_mib,
                                 idle_study=args.idle_study, study_reserve_mib=args.study_reserve_mib,
                                 autobiography=args.autobiography or args.idle_choice, idle_choice=args.idle_choice,
                                 follow_review=args.follow_review)
            serve(args.state.resolve(), options)
        elif args.command=="sense":
            if args.av_assets and (not args.buffer_upgrade or not args.live):
                raise ValueError("AV01 requires the bounded live relay")
            if args.after_owner and not args.buffer_upgrade or args.buffer_upgrade and args.recorded:
                raise ValueError("buffering requires --live --buffer-upgrade")
            if args.buffer_upgrade:
                from n01.live_relay import ingest
                source = os.fdopen(os.dup(sys.stdin.fileno()),"rb")
                perception = None
                if args.av_assets:
                    from n01.av_relay import Source
                    perception = Source(args.av_assets)
                print(json.dumps(ingest(args.state,args.stream,source,MAX_SENSOR,request,args.after_owner,
                                        perception=perception)))
                return
            count = 0
            path = args.state.resolve()/"control.sock"
            for line in sys.stdin.buffer:
                if len(line)>MAX_SENSOR or not line.endswith(b"\n"):
                    raise ValueError("interrupted or oversized sensor packet")
                result = request(path,dict(command="sense",stream=args.stream,
                                          recorded=args.recorded,packet=json.loads(line)))
                if result.get("status")!="accepted":
                    raise ValueError("sensor input not admitted")
                count += 1
            print(json.dumps({"accepted":count,"recorded":args.recorded}))
        else:
            message = {"command": args.command}
            if args.command == "event":
                message["event"] = json.load(args.event_file)
            elif args.command in ("journal", "remember", "withdraw-note"):
                message["subject"] = args.subject
                if args.command != "journal":
                    message["after"] = args.after
                if args.command == "remember":
                    text = sys.stdin.read(402)
                    if len(text) > 401:
                        raise ValueError("note too long")
                    message["text"] = text.removesuffix("\n")
            elif args.command == "how-known":
                message["subject"] = args.subject
            elif args.command == "topic":
                message.update(subject=args.subject, topic=args.topic, operation=args.operation, after=args.after)
            elif args.command == "follow-up":
                message["strategy"] = args.strategy
            elif args.command == "settle":
                message["candidate"] = args.candidate
            print(json.dumps(request(args.state.resolve() / "control.sock", message), ensure_ascii=False, indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"pisces: {getattr(error, 'stderr', None) or error}\n")


if __name__ == "__main__":
    main()
