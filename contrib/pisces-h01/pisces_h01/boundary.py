"""Synchronous, bounded work at Monolith's existing prompt and backoff boundaries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from . import attention, budget, experience, soma
from .codec import Fault, Rejected, number, require, uid
from .config import Control
from .runtime import session
from .store import rows, value


def probe_pending(r, *, capture_object=None):
    captured=[] if capture_object is not None else None
    # At most one successful reading per target in a window. Observer errors
    # leave the forecast open. Each boundary has a global work allowance.
    now = r.now()
    seen = set()
    for p in rows(r.db, """
        SELECT p.* FROM predictions p JOIN decisions d ON d.prediction=p.id
        WHERE d.status='pending' AND p.matcher IN ('file/v1','resource/v1')
              AND p.start<=? AND p.deadline>=?
        ORDER BY p.deadline,p.seq LIMIT ?""", (now, now, r.cfg["auto_probes_per_boundary"])):
        target = json.loads(p["target"])
        item = p["matcher"], p["object"], target.get("field")
        if item in seen or r.now() > p["deadline"]:
            continue
        seen.add(item)
        if p["matcher"] == "file/v1":
            ref=r.probe(p["object"], target.get("field"), [p["id"]])
            if captured is not None and p["object"]==capture_object:
                captured.append((target.get("field"),ref))
        else:
            r.resource(p["object"], [p["id"]])
    return captured


def step(r, phase, ref, delay=0, success=True):
    r.allowance = r.cfg["work_items_per_cycle"]
    if not r.sync():
        raise Fault("backlog")
    if experience.quarantined(r.db):
        raise Rejected("identity_quarantined")
    if phase == "after":
        attention.presented(r, ref)
    soma.sample(r)
    probe_pending(r)
    r.tick()
    if phase == "before":
        scoped = (os.environ.get("HEADLONG_H01_MANAGED") == "2" and
                  os.environ.get("HEADLONG_H01_WORKSPACE") == "1")
        return "" if scoped else attention.prepare(r, ref)
    dispatcher = (r.control.identity / "run/dispatcher.token").is_file()
    return str(attention.advance(r, delay, dispatcher=dispatcher and success))


def main():
    c = Control(os.environ["HEADLONG_H01_CONTROL"])
    if not c.cfg["h01_enabled"]:
        return
    c.check_identity()
    require(os.environ.get("LLM_PROVIDER") == "adapter"
            and Path(os.environ["LLM_ADAPTER"]).resolve() == budget.GATE
            and budget.snapshot(c.directory), "restricted_provider_required")
    phase = sys.argv[1]
    if phase=="render":
        from .render import render
        return render(sys.argv[2:],os.environ.get("HEADLONG_H01_MANAGED")=="2")
    if os.environ.get("HEADLONG_H01_MANAGED") == "2" and phase not in ("before", "after"):
        from .continuity.transport import native_hook
        return native_hook(sys.argv[1:])
    if phase=="gap":
        from .native_model import boundary
        require(len(sys.argv)==3 and os.environ.get("HEADLONG_H01_WINDOW")=="1","private_window")
        if not boundary(c,sys.argv[2]):
            sys.exit(78)
        return
    require(phase in ("before", "after"), "phase")
    ref = sys.stdin.read(128).strip()
    delay, success = 0, True
    if phase == "after":
        delay = number(int(sys.argv[2]), 0, 86400, integer=True)
        success = sys.argv[3] == "0"
    with session(c, timeout=.5) as r:
        result = step(r, phase, ref, delay, success)
    if result:
        print(result)
