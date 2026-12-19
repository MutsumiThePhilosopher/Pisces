"""One foreground grant. Control receipts only, never prompts, thoughts, document bytes or keys."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import os
import time

from pisces_h01.codec import Fault, canonical, fields, number, parse, require
from pisces_h01.config import private, write_private
from .vault import sync_dir

INTERVAL = 15 * 60
MAX_CALLS = 132
MAX_WAKES = 44
PER_WAKE = 3
WINDOW = 310
assert MAX_WAKES*PER_WAKE == MAX_CALLS


def cutoff(s):
    t = datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return int(t.timestamp())


def slots(start, end):
    number(start, 0, integer=True)
    number(end, start+WINDOW, start+11*3600, integer=True)
    return list(range(start, end-WINDOW+1, INTERVAL))[:MAX_WAKES]


def create(folder, end, live, public, *, start=None, articles=False, once=False):
    require(type(articles) is bool and (public or not articles), "science_flag")
    now = int(time.time()) if start is None else start
    plan = slots(now, end)
    require(type(once) is bool and (not once or len(plan)==1), "single_wake")
    require(folder.resolve() == folder and not folder.exists(), "new_grant")
    folder.mkdir(mode=0o700)
    write_private(folder/"grant", canonical(dict(start=now, until=end, model_calls=PER_WAKE if once else MAX_CALLS,
        per_wake=PER_WAKE, every=INTERVAL, real=live, allow_public=public, allow_science=articles, planned=len(plan))).encode())
    sync_dir(folder)
    return plan


def read(folder, file):
    # A shared wake has up to 180 charges including in-run conversations.
    # Only these two typed ledger summaries can include their subranges.
    limit=32768 if file.startswith(("follow-","result-")) else 8192
    with private(private(folder, True)/file).open("rb") as src:
        return parse(src.read(limit+1),limit)


def state(folder):
    g = read(folder, "grant")
    with private(folder/"grant").open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:
            running = True
    events = [read(folder, p.name) for p in sorted(folder.glob("pulse-*.json"))]
    completed = [q for q in events if q["state"] == "completed"]
    turns = len(list(folder.glob("turn-*")))
    totals = {k:sum(q.get(k, 0) for q in events) for k in ("in_tok","out_tok","submitted","web_reads")}
    totals["unmetered"] = sum(q.get("unmetered",q.get("submitted",0) if q["state"]=="failed" else 0)
                              for q in events)
    totals["partial"] = sum(q["state"]=="partial" for q in events)
    totals["checkpoints"] = sum("checkpoint" in q for q in events)
    totals["native_totals"] = {k:sum(q.get("counts",{}).get(k,0) for q in events)
                               for k in ("thought","action","observation","idle","final","error","shell-output",
                                         "message","delivery","h01.request")}
    return dict(**g, running=running, paused=(folder/"pause").exists(), stop_requested=(folder/"stop").exists(),
                external_messaging=False, started=len(events), completed=len(completed), reserved=turns,
                failed=sum(q["state"] in ("failed","partial") for q in events),
                last=events[-1] if events else None, **totals)


def control(folder, op):
    private(folder, True)
    if op in ("pause","stop"):
        if not (folder/op).exists():
            write_private(folder/op,b"")
    elif op == "resume":
        require(not (folder/"stop").exists(), "grant_stopped")
        if (folder/"pause").exists():
            private(folder/"pause").unlink()
    else:
        require(op == "status", "operation")
    sync_dir(folder)
    return state(folder)


class Grant:
    """A fixed wall and monotonic deadline. Nothing in an identity can change either."""

    def __init__(self, path, *, clock=time.time, elapsed=time.monotonic):
        self.path = path
        g = read(path,"grant")
        self.start, self.end = g["start"], g["until"]
        self.quota = g["model_calls"]
        require(self.quota == MAX_CALLS or (self.quota == PER_WAKE and
                len(slots(self.start,self.end)) == 1), "changed_limits")
        self.clock, self.elapsed = clock, elapsed
        self.limit = elapsed() + max(0, self.end-clock())
        self.index = 0

    def left(self):
        return min(self.limit-self.elapsed(), self.end-self.clock())

    def stopping(self):
        return self.left() <= 0 or (self.path/"stop").exists()

    def authorize(self, seconds=0):
        require(not self.stopping() and not (self.path/"pause").exists()
                and self.left() >= seconds, "grant_inactive")

    def reserve(self):
        self.authorize(120)
        require(1 <= self.index <= self.quota // PER_WAKE and 0 <= self.used < PER_WAKE, "turn_quota")
        fd = self.path / f"turn-{self.index:02}-{self.used+1}"
        write_private(fd, b"")
        self.used += 1
        sync_dir(self.path)
        self.authorize(120)

    def store(self, stats):
        temp = self.path/"new-receipt"
        write_private(temp, canonical(stats).encode())
        os.replace(temp, self.path/f"pulse-{self.index:02}.json")
        sync_dir(self.path)

    def run(self, plan, callback, *, wait=time.sleep, recover=None):
        """Fixed slots, no catch-up burst, new traffic only while the original grant is held."""
        with private(self.path/"grant").open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(plan == slots(self.start,self.end), "grant_plan")
            closed=self.path/"closed"
            lost=0
            previous = None
            if recover is None:
                require(not any(self.path.glob("pulse-*.json")) and not closed.exists(),"one_shot")
            else:
                # The only caller is an explicit, foreground operator command.
                # It verifies every previous receipt before returning the immutable suffix.
                self.authorize(WINDOW)
                index,checkpoints,next_slot,last_start=recover(self)
                self.index=index
                lost=index-checkpoints
                require(0<lost<index<len(plan) and next_slot in plan,"recovery_plan")
                plan=plan[plan.index(next_slot):]
                previous=self.elapsed()-max(0,self.clock()-last_start)
                closed=self.path/f"closed-{index:02}"
                require(not os.path.lexists(closed),"already_closed")
            try:
                for scheduled in plan:
                    due = self.elapsed()+max(0, scheduled-self.clock())
                    if previous is not None:
                        due = max(due, previous+INTERVAL)
                    while self.elapsed() < due and not self.stopping():
                        wait(min(2, max(0, due-self.elapsed())))
                    if self.stopping() or self.left() < WINDOW:
                        break
                    if (self.path/"pause").exists() or self.clock() >= scheduled+INTERVAL:
                        continue
                    if previous is not None and self.elapsed()-previous < INTERVAL-1:
                        # Prevent a wall clock jump from creating an early new call.
                        continue
                    self.authorize(WINDOW)
                    self.index += 1
                    self.used = 0
                    require(not os.path.lexists(self.path/f"pulse-{self.index:02}.json"),"pulse_collision")
                    previous = self.elapsed()
                    record = dict(index=self.index, scheduled=scheduled, started=int(self.clock()),
                                  state="in_progress")
                    self.store(record)
                    try:
                        report = callback(self.index, self)
                        record.update(ended=int(self.clock()), state="failed", reserved=self.used,
                                      submitted=report.get("provider_turns",0),
                                      web_reads=len(report.get("public_sources",[])))
                        if report["ok"]:
                            result = report["result"]
                            require(result["edition"] == self.index-lost and self.used == result["calls"]
                                    and not result["sent_external"], "grant_accounting")
                            record.update(state="completed" if result["complete"] else "partial",
                                          counts=result["counts"], paused=result["paused"],
                                          presented=result["presented"], draft_opening=result["draft_opening"],
                                          checkpoint=report["checkpoint"], replay=result["replay_matches"],
                                          ledger=result["ledger_matches"],
                                          shell_exits=result.get("shell_exits",[]),
                                          unmetered=len(result.get("interrupted", [])), **result["usage"])
                            if result.get("interrupted"):
                                record.update(failure="provider_network")
                            if self.quota == PER_WAKE:
                                # Labels are strictly bounded. Never store any provider text.
                                calls = report.get("requests", [])
                                levels = [x.get("effort") for x in calls if x.get("hint")=="monolith"]
                                from pisces_h01.codex_rpc import ACTIVE_EFFORTS
                                if levels and all(k in ACTIVE_EFFORTS for k in levels):
                                    record["efforts"] = levels
                                if calls and all("think_tok" in x.get("usage",{}) for x in calls):
                                    record["think_tok"] = sum(number(x["usage"]["think_tok"],0,10**7,
                                        integer=True) for x in calls)
                        else:
                            record.update(failure=report.get("failure","unknown"))
                            if "controller" in report:
                                record.update(controller=report["controller"])
                        self.store(record)
                        if not report["ok"]:
                            break
                    except BaseException as exc:
                        record.update(ended=int(self.clock()),reserved=self.used, state="failed",
                                      failure=type(exc).__name__)
                        self.store(record)
                        raise
            finally:
                write_private(closed,b"")
                sync_dir(self.path)
        return state(self.path)
