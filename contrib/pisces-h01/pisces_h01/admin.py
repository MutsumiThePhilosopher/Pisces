"""Operator-only entry point. Never mounted into generated code."""
from __future__ import annotations

import os
from pathlib import Path

from . import budget, soma
from .adapter import Adapter, find_log
from .cli import control, status, stdin
from .codec import Rejected, fields, require, uid
from .config import Control
from .runtime import describe, session
from .store import lock

HELP = """headlong-h01-control init NEW_CONTROL_DIR IDENTITY_DIR ROOT_UUID
Set HEADLONG_H01_CONTROL to that absolute control directory for all other operations.
No-argument operations: enable | disable | sync | sample | tick | pause | resume
JSON object on stdin: configure | offline-budget | probe | resource | signal | coverage
                      report | contract | rule | bind | mapping | attest | statement | authority
The directory must be protected and outside the identity. No operation starts an identity."""

SIGNATURES = {
    "probe": (["path"], ["refs", "field"]),
    "resource": (["metric"], ["refs"]),
    "signal": (["topic", "obj", "outcome"], ["refs", "occurred_at", "branch", "instance"]),
    "coverage": (["topic", "obj", "start", "end", "refs"], []),
    "report": (["prop", "ref", "source_id", "reason"], ["polarity", "source_class", "withdraw"]),
    "contract": (["ids", "reason"], []),
    "bind": (["fork", "mode"], []),
    "attest": (["step", "network", "handle"], []),
}


def main(args):
    if not args or args[0] in ("help", "--help"):
        print(HELP)
        return
    cmd = args[0]
    if cmd == "init":
        require(len(args) == 4, "usage")
        directory, identity, root = args[1:]
        path = Path(identity).resolve(strict=True)
        _, header = find_log(path / "trajectories", uid(root))
        require("parent_traj" not in header, "not_root")
        return status(Control.create(directory, path, root))
    require(len(args) == 1, "usage")
    c = control()
    require(c, "not_configured")
    if cmd in ("pause", "resume"):
        budget.pause(c.directory, cmd == "pause")
        return status(c)
    if cmd in ("configure", "enable", "disable", "offline-budget"):
        with lock(c):
            if cmd == "offline-budget":
                data = fields(stdin(), ["max_calls", "max_seconds", "max_output"])
                budget.create(c.directory, "offline-h01", **data)
                return status(c)
            changes = stdin() if cmd == "configure" else {"h01_enabled": cmd == "enable"}
            return status(c.configure(changes))
    with session(c) as r:
        r.drain()
        if cmd == "sync":
            return describe(r.db)
        if cmd == "sample":
            return {"id": soma.sample(r, force=True)}
        if cmd == "tick":
            return {"id": r.tick()}
        if cmd in SIGNATURES:
            data = fields(stdin(), *SIGNATURES[cmd])
            return {"id": getattr(r, cmd)(**data)}
        if cmd in ("mapping", "statement", "authority", "rule"):
            return {"id": getattr(r, cmd)(stdin())}
        raise Rejected("usage")
