"""Read-only projection queries and narrow, schema-checked model proposals."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import re
import uuid

from . import (ALGORITHM, VERSION, attention, belief, budget, channel, events,
               experience, predict, soma)
from .adapter import Adapter, TRAJ
from .codec import (Fault, Rejected, canonical, fields, name, parse, public_data, require, text,
                    uid, unique_ids)
from .config import Control
from .runtime import describe, proposal, replay, session
from .store import connect, lock, state_digest, value

HELP = """Pisces H01 v1.0. UTF-8 JSON on stdin. All times are UTC milliseconds.
Read: status | doctor | world query | belief explain UUID | predict list [STATE]
      episode query | relation query ACCOUNT | inspect context [SELECTION] | receipt REQUEST
Private wake only: shelf list | shelf info | shelf read PAGE | shelf find WORD [OFFSET]
      shelf read FIRST-LAST | shelf read chars START END | shelf read paragraph NUMBER
      Pages and paragraphs start at 1. Character ranges use Unicode offsets, zero-based, end exclusive.
      Find returns paragraph, offset, end, version and next. files read NAME accepts the same ranges.
      web list | web read SOURCE [EDITION] | web compare SOURCE [EDITION] | web find WORD
      web search (JSON query, 1 to 72 characters on stdin) | web open (JSON url and optional page on stdin)
      Only when explicitly granted. Anonymous public HTTPS, no personal data or private excerpts.
      files list | files read NAME [PAGE] | files create NAME | files append NAME
      Files use .md .txt .json .csv in the working directory. Write UTF-8 text via stdin.
      Public snapshots: geomagnetic, seismic, weather and opt-in science. No URL input or upload.
      Comparisons refer to report data in adjacent editions. Web find scans local science excerpts only.
Model proposals: world propose | belief revise | predict register | predict cancel
      episode link | relation propose | imagine | attention respond
Operator only: replay [NEW_FILENAME]. Never launches an identity or sends a message.
world query: {"prop":{"predicate":"file.exists","args":["item.txt"],"scope":"latest:world"}}
world propose: {"op":"entity","data":{"id":"a","kind":"object","label":"A"}}
               {"op":"predicate","data":{"name":"color","types":["entity","text"]}}
               {"op":"claim","data":{"prop":{"predicate":"color","args":[{"entity":"a"},"red"]},"reason":"tentative"}}
belief revise: {"op":"withdraw","data":{"withdraw":["EVIDENCE_UUID"],"reason":"outdated"}}
predict register: {"target":{"matcher":"file/v1","object":"item.txt","test":"exists"},"outcomes":["yes","no"],"probabilities":[0.7,0.3],"horizon_ms":60000}
Digital change target for predict register: {"matcher":"event/v1","topic":"web.snapshot.v1","object":"weather"}
      Use outcomes ["changed","same"] and an explicit time window. Missing pairs give no observation.
episode link: {"steps":["NATIVE_STEP_UUID"],"topics":["topic"]}
episode query: {"topic":"topic"}
imagine: {"hypothesis":"a possibility"}
attention respond: {"selection":"UUID","candidate":"UUID","decision":"defer","reason":"unclear"}
The sandbox probe root is the approved subdirectory of the working directory.
Claims are proposals. Do not copy secrets or personal message bodies. No send, observation or control capability."""

OPS = {
    "world propose": ("entity", "alias", "predicate", "claim"),
    "belief revise": ("revise", "withdraw", "claim"),
    "predict register": ("register",), "predict cancel": ("cancel",),
    "episode link": ("episode",), "relation propose": ("relation",),
    "imagine": ("imagine",), "attention respond": ("respond",),
}
READ = {"world query": 0, "belief explain": 1, "predict list": (0, 1),
        "episode query": 0, "relation query": 1, "inspect context": (0, 1), "receipt": 1}


def stdin():
    data = public_data(fields_dict(parse(sys.stdin.buffer.read(16385))))
    # Expand only contract fields carrying IDs, never textual claims or arguments.
    for obj in [data, data.get("data")]:
        if not isinstance(obj, dict):
            continue
        for key in ("refs", "steps", "goals", "condition_refs", "belief_refs", "links", "grounds",
                    "selection", "candidate", "withdraw", "message", "prediction", "step", "branch",
                    "ref", "request_id", "fork", "ids"):
            if key in obj:
                v = obj[key]
                obj[key] = [expand(x) for x in v] if type(v) is list else expand(v)
    return data


def expand(v):
    return str(uuid.UUID(v)) if isinstance(v, str) and re.fullmatch("[0-9a-f]{32}", v) else v


def fields_dict(obj):
    require(type(obj) is dict, "object")
    return obj


def control():
    return Control(os.environ["HEADLONG_H01_CONTROL"]) if os.getenv("HEADLONG_H01_CONTROL") else None


class View:
    """No private key, operator settings, issuer or root changes inside the Bash sandbox."""
    def __init__(self):
        self.root = uid(os.environ["ROOT_TRAJ_ID"])
        self.trajectories = Path(os.environ["TRAJ_DIR"])
        self.view = Path(os.environ["HEADLONG_H01_VIEW"])
        self.cfg = {"h01_enabled": True}


@contextmanager
def reading(c, diagnostic=False):
    with closing(connect(c.view, read_only=True)) as db:
        db.execute("BEGIN")
        require(value(db, "SELECT v FROM metadata WHERE k='identity'") == c.root and
                value(db, "SELECT v FROM metadata WHERE k='algorithm'") == ALGORITHM, "identity_or_version")
        if not diagnostic:
            require(c.cfg["h01_enabled"], "disabled")
            require(not experience.quarantined(db), "identity_quarantined")
        yield db


def status(c):
    info = dict(version=VERSION, algorithm=ALGORITHM, enabled=c.cfg["h01_enabled"], identity=c.root,
                projection="absent", budget=None)
    if isinstance(c, Control):
        info.update(config_hash=c.hash, budget=budget.snapshot(c.directory))
    if c.view.exists():
        with reading(c, True) as db:
            info.update(describe(db), projection="present", quarantined=experience.quarantined(db),
                        soma=soma.latest(db))
    return info


def doctor(c):
    info = status(c)
    host = isinstance(c, Control)
    checks = dict(python=sys.version_info >= (3, 10), native_traj=os.access(TRAJ, os.X_OK),
                  dependencies=all(shutil.which(x) for x in ("jq", "bash", "timeout", "setsid")),
                  json_sql=sqlite3.sqlite_version_info >= (3, 38, 0), single_identity=True)
    if host:
        from sandbox.profile import preflight
        info["lab"] = preflight()
        checks.update(bwrap=bool(shutil.which("bwrap")), provider_gate=os.access(budget.GATE, os.X_OK))
    else:
        checks["native_traj"] = os.access("/lab/read/traj", os.X_OK)
    adapter = Adapter(c)
    info["log_bytes"] = adapter.path.stat().st_size
    if c.view.exists():
        with reading(c, True) as db:
            digest = state_digest(db)
            checks.update(integrity=value(db, "PRAGMA quick_check") == "ok",
                          log_current=info["offset"] == info["log_bytes"],
                          clean=not (info.get("faults") or info.get("quarantined") or
                                     info["waiting"] or info["unpublished"] or info["pending"]),
                          no_duplicate_effects=not value(db, """SELECT 1 FROM effects e
                              LEFT JOIN events t ON e.id=t.id WHERE e.published AND t.id IS NULL"""))
        if host:
            rebuilt = replay(c)
            checks["replay_matches"] = digest == rebuilt["digest"]
        info["digest"] = digest
    cap = info["budget"]
    info["model"] = "unconfigured" if cap is None else cap["mode"]
    info["live_authorized"] = bool(cap and cap["mode"] == "gguf" and not cap["paused"]
                                   and not cap["expired"] and cap["calls_remaining"])
    info["runtime_ready"] = bool(host and info["lab"]["isolated_blocks"] and cap
                                 and cap["calls_remaining"] and not cap["paused"]
                                 and not cap["expired"] and c.cfg["h01_enabled"]
                                 and not c.cfg["external_delivery_enabled"] and all(checks.values())
                                 and (cap["mode"] == "offline" or info["lab"]["live_ready"]))
    return dict(info, checks=checks, ok=all(checks.values()))


def submit(c, verb, obj):
    if len(OPS[verb]) == 1 and "data" not in obj:
        obj = {"op": OPS[verb][0], "data": obj}
    fields(obj, ("op", "data"), ("refs", "request_id"))
    op = obj["op"]
    require(op in OPS[verb], "operation")
    data = proposal(op, obj["data"])
    refs = unique_ids(obj.get("refs", []))
    row = events.request(op, data, c.root, refs or [c.root], obj.get("request_id"))
    if isinstance(c, Control):
        with session(c) as r:
            receipt = r.propose(op, data, refs, row["step_id"])
    else:
        with reading(c):
            pass
        receipt = channel.submit(row)
    return dict(request=row["step_id"], id=receipt, status="accepted", operation=op)


def query(c, verb, args):
    expected = READ[verb]
    require(len(args) in (expected if type(expected) is tuple else (expected,)), "usage")
    with reading(c) as db:
        if verb == "world query":
            return belief.query(db, stdin())
        if verb == "belief explain":
            return belief.explain(db, args[0])
        if verb == "predict list":
            return predict.report(db, *args)
        if verb == "episode query":
            q = stdin()
            if "id" in q:
                q["id"] = expand(q["id"])
            return experience.episodes(db, q, original=Adapter(c).original)
        if verb == "relation query":
            return experience.relations(db, args[0])
        if verb == "inspect context":
            return attention.inspect(db, *args)
        if verb == "receipt":
            row = db.execute("SELECT * FROM requests WHERE id=?", (uid(args[0]),)).fetchone()
            return dict(row) if row else {"status": "unknown"}


def main(args):
    if not args or args[0] in ("help", "--help", "-h"):
        print(HELP)
        return
    c = control()
    if args[0] == "replay":
        require(c and len(args) <= 2, "operator_only")
        dest = ":memory:" if len(args) == 1 else c.directory / name(args[1])
        with lock(c):
            if dest != ":memory:" and c.view.exists():
                with reading(c):
                    pass
            return replay(c, dest)
    if c is None:
        require(os.getenv("HEADLONG_H01_VIEW"), "not_configured")
        c = View()
    if args == ["status"]:
        return status(c)
    if args == ["doctor"]:
        return doctor(c)
    count = 1 if args[0] in ("receipt", "imagine") else 2
    verb = " ".join(args[:count])
    if args[0] in ("shelf", "web", "files"):
        from .library import files, library_command, SHELF
        require(isinstance(c, View) and SHELF.is_dir() and len(args) >= 2, "private_wake_only")
        if verb in ("web search", "web open"):
            from .public_read import request
            with reading(c):
                require(len(args) == 2, "usage")
                req = request(args[1], stdin())
            # Never hold a projection reader lock over a network trip.
            return channel.read_public(req)
        with reading(c):
            if args[0] == "files":
                return files(verb, args[2:], Path("/lab/notes"))
            return library_command(verb, args[2:])
    if verb in OPS:
        require(len(args) == count, "usage")
        return submit(c, verb, stdin())
    if verb in READ:
        return query(c, verb, [expand(x) for x in args[count:]])
    raise Rejected("usage")


def run(fn):
    try:
        data = fn(sys.argv[1:])
        if data is not None:
            print(canonical(data))
        if isinstance(data, dict) and data.get("ok") is False:
            return 3
        return 0
    except Rejected as e:
        print(canonical({"error": str(e)}), file=sys.stderr)
        return 2
    except (Fault, OSError, sqlite3.Error, KeyError, ValueError, TypeError) as e:
        code = str(e) if isinstance(e, Fault) else type(e).__name__
        print(canonical({"error": code}), file=sys.stderr)
        return 75 if code in ("writer_busy", "backlog", "published_backlog", "proposal_backlog") else 3
