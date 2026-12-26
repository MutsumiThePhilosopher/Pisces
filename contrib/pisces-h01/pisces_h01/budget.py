"""Operator control plane for the isolated lab. Reserve a call before running an adapter."""
from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sys
import time

from .codec import (Fault, Rejected, flag, millis, name, number, one, require, text)
from .config import private
from . import limits
from .store import connect, value

BASE = Path(__file__).resolve().parents[1]
GATE = BASE / "admin/headlong-h01-gate"
FILENAME = "budget.sqlite"


def create(directory, model, *, max_calls, max_seconds, max_output, seed=0,
           weights=None, interpreter=None, authorized=False, challenge=False, native_trial=False,
           private_session=False, shared_output=None, shared_timeout=None, managed=False):
    """Only pinned adapters. No model-selected commands or endpoints."""
    d = private(Path(directory).resolve(strict=True), True)
    mode = "offline"
    name(model, 96)
    number(max_calls, 1, 2000, integer=True)
    number(max_output, 1, 16384, integer=True)
    number(max_seconds, 1, 86400, integer=True)
    number(seed, 0, 2**31-1, integer=True)
    if shared_output is not None:
        require(private_session is True, "not_private_session")
        number(shared_output, 1, limits.SHARED_OUTPUT, integer=True)
    if shared_timeout is not None:
        require(private_session is True, "not_private_session")
        number(shared_timeout, 1, limits.SHARED_SECONDS, integer=True)
    if managed:
        require(managed is True and not (private_session or native_trial or challenge)
                and weights is None and interpreter is None and model == "h01-managed", "continuity_cap")
        mode = "continuity_pending"
    elif private_session:
        require(private_session is True and authorized is True and not native_trial and not challenge
                and weights is None and interpreter is None and model in ("gpt-6.1-terra","gpt-offline-terra")
                and max_calls <= 180 and max_seconds <= 10800 and max_output <= 2048, "private_cap")
        mode = "private_session"
    elif native_trial:
        require(authorized is True and not challenge and model.startswith("gpt-") and weights is None
                and interpreter is None and max_calls <= 6 and max_seconds <= 300 and max_output <= 2048,
                "native_trial_cap")
        mode = "native_trial"
    elif challenge:
        require(authorized is True and model == "h01-diagnostic" and weights is None
                and interpreter is None and max_calls == 1 and max_seconds <= 150
                and max_output <= 256, "diagnostic_cap")
        mode = "challenge"
    elif weights is not None:
        require(authorized is True and interpreter, "live_authorization_required")
        # Repeat this check in the worker's own proc mount, independently
        # of the experiment launcher's host-side isolation checks.
        require(Path("/proc/thread-self/children").is_file(), "termination_required")
        mode = "gguf"
        weights = Path(weights).resolve(strict=True)
        require(weights.is_file() and weights.suffix == ".gguf", "model_file")
        interpreter = Path(interpreter).absolute()
        require(interpreter.is_file() and os.access(interpreter, os.X_OK), "interpreter")
    else:
        require(model == "offline-h01" and interpreter is None, "offline_only")
    with closing(connect(d / FILENAME, create=True)) as db, db:
        db.executescript("""
            CREATE TABLE cap (model TEXT, mode TEXT, max_calls INTEGER, max_output INTEGER,
                              started INTEGER, expires INTEGER, paused INTEGER, seed INTEGER,
                              weights TEXT, interpreter TEXT, monotonic_end INTEGER, shared_output INTEGER,
                              shared_timeout INTEGER);
            CREATE TABLE reservations (n INTEGER PRIMARY KEY, ts INTEGER, run TEXT, prompt_bytes INTEGER,
                                       max_output INTEGER);
        """)
        db.execute("INSERT INTO cap VALUES(?,?,?,?,?,?,0,?,?,?,?,?,?)",
                   (model, mode, max_calls, max_output, millis(), millis()+max_seconds*1000,
                    seed, str(weights or ""), str(interpreter or ""),
                    time.monotonic_ns()//1000000+max_seconds*1000, shared_output, shared_timeout))


def snapshot(directory):
    path = Path(directory) / FILENAME
    if not path.exists():
        return None
    with closing(connect(path, read_only=True)) as db, db:
        db.execute("BEGIN")
        c = dict(db.execute("SELECT * FROM cap").fetchone())
        n = value(db, "SELECT count(*) FROM reservations")
    return dict(model=c["model"], mode=c["mode"], calls_used=n, calls_limit=c["max_calls"],
                calls_remaining=c["max_calls"]-n, max_output=c["max_output"], expires=c["expires"],
                paused=bool(c["paused"]) or c["mode"] == "continuity_pending", expired=millis() >= c["expires"] or
                time.monotonic_ns()//1000000 >= c["monotonic_end"])


def pause(directory, state=True):
    with closing(connect(Path(directory) / FILENAME)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE cap SET paused=?", (flag(state),))


def reserve(directory, model, requested_output, prompt_bytes, run, *, adapter_args=None):
    with closing(connect(Path(directory) / FILENAME)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        cap = dict(db.execute("SELECT * FROM cap").fetchone())
        n = value(db, "SELECT count(*) FROM reservations")
        require(cap["mode"] not in ("continuity", "continuity_pending") and cap["model"] == model, "model_mismatch")
        require(not cap["paused"], "paused")
        require(n < cap["max_calls"] and millis() < cap["expires"] and
                time.monotonic_ns()//1000000 < cap["monotonic_end"], "budget_exhausted")
        ceiling = cap["max_output"]
        if cap["mode"] == "private_session" and cap.get("shared_output") and adapter_args:
            from .native_model import system_text
            if limits.private_shell(system_text(adapter_args)):
                ceiling = number(cap["shared_output"], 1, limits.SHARED_OUTPUT, integer=True)
        maximum = min(ceiling, number(requested_output, 1, integer=True))
        db.execute("INSERT INTO reservations VALUES(?,?,?,?,?)",
                   (n+1, millis(), text(run, 128, empty=True), prompt_bytes, maximum))
        return cap, maximum, n


def adapter():
    # The native adapter contract supplies a bounded file for stdin and
    # a separate path for the system prompt. No arguments contain secrets.
    args = sys.argv[1:]
    require(len(args) >= 4 and args[0] == "--model" and args[2] == "--max-tokens", "adapter")
    d = private(Path(os.environ["HEADLONG_H01_CONTROL"]).resolve(strict=True), True)
    prompt_bytes = os.fstat(0).st_size
    if "--system-prompt-file" in args:
        prompt_bytes += os.stat(args[args.index("--system-prompt-file")+1]).st_size
    if os.environ.get("HEADLONG_H01_MANAGED") == "2":
        from .meter import OUTER_FRAME
        ceiling=OUTER_FRAME if os.environ.get("HEADLONG_H01_NATIVE_HISTORY")=="1" else 2*1024*1024
        require(0 < prompt_bytes <= ceiling, "input_limit")
        from .continuity.transport import native_exchange
        native_exchange(args)
        sys.exit(0)
    require(0 < prompt_bytes <= 2*1024*1024, "input_limit")
    run = os.environ.get("LLM_RUN_ID", os.environ.get("SHELLM_RUN_STEP_ID", ""))
    cap, output, n = reserve(d, args[1], int(args[3]), prompt_bytes, run, adapter_args=args)
    args[3] = str(output)
    if cap["mode"] == "private_session":
        from .native_model import exchange
        require(0 <= n < cap["max_calls"] <= 180 and output <= limits.SHARED_OUTPUT, "private_cap")
        exchange(args, n, capacity=cap["max_calls"], shared=True,
                 timeout=cap.get("shared_timeout") or limits.WORKER_SECONDS,end_ms=cap["monotonic_end"])
        sys.exit(0)
    if cap["mode"] == "native_trial":
        from .native_model import exchange
        require(0 <= n < cap["max_calls"] <= 6 and output <= 2048, "trial_limit")
        exchange(args, n)
        sys.exit(0)
    if cap["mode"] == "challenge":
        from .diagnostic import exchange
        require(n == 0 and cap["max_calls"] == 1 and output >= 64 and
                cap["model"] == "h01-diagnostic", "diagnostic_cap")
        exchange(d, args)
        sys.exit(0)
    safe = ("HOME", "TMPDIR", "LANG", "TZ", "LLM_RUN_ID", "LLM_USAGE_FILE")
    env = {k: os.environ[k] for k in safe if k in os.environ}
    env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
    if cap["mode"] == "offline":
        for k, v in os.environ.items():
            if k.startswith("OFFLINE_"):
                env[k] = v
        path = str(BASE / "tests/fake_provider.py")
        os.execve(path, [path, *args], env)
    require(cap["mode"] == "gguf", "adapter_mode")
    # Local CPU only. The runner also wraps the trial in a network namespace.
    env.update(HEADLONG_H01_WEIGHTS=cap["weights"], HEADLONG_H01_SEED=str((cap["seed"]+n) % 2**31))
    python = cap["interpreter"]
    os.execve(python, [python, "-I", str(BASE / "experiments/gguf.py"), *args], env)

def provision(directory, controls):
    """Local mirror. Only gateway packets bind a v2 reservation to a provider.
    This is a fresh runtime directory. Never reset/reinterpret an old cap.
    """
    g = controls.grant
    controls.check(None)
    create(directory, "h01-managed", max_calls=g.calls, max_output=g.ordinary_receive,
           max_seconds=max(1, (controls.left()+999)//1000), managed=True)
    with closing(connect(Path(directory)/FILENAME)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE cap SET max_output=?,"
                   "expires=MIN(expires,?),monotonic_end=MIN(monotonic_end,?)",
                   (max(g.receive,g.ordinary_receive), g.until_ms, time.monotonic_ns()//1000000+controls.left()))
        db.execute("CREATE TABLE mirror (id TEXT PRIMARY KEY,ordinal INTEGER UNIQUE,policy TEXT,"
                   "provider TEXT,model TEXT,role TEXT,sha TEXT)")
        db.execute("CREATE TABLE owner (id TEXT PRIMARY KEY,policy TEXT)")
        db.execute("INSERT INTO owner VALUES(?,?)", (g.id,g.fingerprint))


def activate(directory, controls):
    """Arm only this pending mirror. An independent operator pause wins."""
    g = controls.grant
    with closing(connect(Path(directory) / FILENAME)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        controls.check(None)
        result = db.execute("""UPDATE cap SET mode='continuity'
                              WHERE mode='continuity_pending' AND model='h01-managed' AND NOT paused
                                AND expires>? AND monotonic_end>?
                                AND EXISTS (SELECT 1 FROM owner WHERE id=? AND policy=?)""",
                            (millis(), time.monotonic_ns()//1000000, g.id, g.fingerprint))
        require(result.rowcount == 1, "not_permitted")


def reserve_packet(directory, controls, packet):
    e = packet.envelope
    g = controls.grant
    packet.validate(g.backends[e["provider"]])
    with closing(connect(Path(directory)/FILENAME)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        cap = dict(db.execute("SELECT * FROM cap").fetchone())
        controls.check(e["role"],e["fence"])
        require(cap["mode"]=="continuity" and cap["model"]=="h01-managed" and
                not cap["paused"] and millis()<cap["expires"] and
                time.monotonic_ns()//1000000 < cap["monotonic_end"] and
                e["grant"] == g.id and e["policy"] == g.fingerprint and
                db.execute("SELECT 1 FROM owner WHERE id=? AND policy=?",
                           (g.id, g.fingerprint)).fetchone(), "grant_mismatch")
        n = value(db,"SELECT count(*) FROM reservations")+1
        require(n <= min(cap["max_calls"], g.calls) and e["receive"] <= cap["max_output"] and
                n == value(db,"SELECT count(*)+1 FROM mirror"), "budget_exhausted")
        require(not db.execute("SELECT 1 FROM mirror WHERE id=?", (e["request"],)).fetchone(),
                "duplicate_turn")
        db.execute("INSERT INTO mirror VALUES(?,?,?,?,?,?,?)", (e["request"],n,e["policy"],
                   e["provider"],e["model"],e["role"],e["payload_hash"]))
        db.execute("INSERT INTO reservations VALUES(?,?,?,?,?)", (n,millis(),e["request"],
                   len(packet.raw),e["receive"]))
        return dict(id=e["request"], ordinal=n, bytes=len(packet.raw), sha=e["payload_hash"])
