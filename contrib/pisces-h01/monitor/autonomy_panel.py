"""Bounded view of one explicitly mounted, synthetic autonomy trace."""
import json
import os
from pathlib import Path
import re
import stat
import time


TRACE = Path("/run/eye/autonomy.jsonl")
CONTRACT = Path("/run/eye/autonomy-contract.json")
TRACE_LIMIT = 4 * 1024 * 1024
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SOURCES = ("desktop", "paired", "other", "unknown")
CAPABILITIES = ("staged_local", "desktop_io", "web_read", "memory_read")
RESULTS = ("finished", "failed", "cancelled", "rejected", "unknown")
CARE = ("common_care_concern", "common_self_regulation")


def read_mounted(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        mode = os.fstat(stream.fileno())
        if not stat.S_ISREG(mode.st_mode) or mode.st_uid != 0 or mode.st_mode & 0o077:
            raise ValueError("untrusted mount")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("observation limit")
        return data


def integer(value):
    return type(value) is int and 0 < value <= 2**53 - 1


def known(value, choices, default=None):
    return value if type(value) is str and value in choices else default


def summarize(contract, records, now):
    grant = contract.get("grant")
    until = contract.get("lease_until_ms")
    if not isinstance(grant, str) or not UUID.fullmatch(grant) or not integer(until):
        raise ValueError("invalid assignment")

    inputs = {}
    requests = set()
    pending = set()
    delivered = set()
    jobs = set()
    finished = failed = concerned = 0
    sources = dict.fromkeys(SOURCES, 0)
    opened = closed = focus = False
    latest_input = latest_action = last_at = None
    last_presented = None
    recent = []

    for event in records:
        if event.get("grant") != grant:
            raise ValueError("different grant")
        kind, at, detail = event.get("kind"), event.get("at_ms"), event.get("details")
        if not integer(at) or not isinstance(detail, dict):
            raise ValueError("invalid observation")
        last_at = at
        if kind == "runtime.opened":
            opened = True
        elif not opened:
            raise ValueError("no signed owner opening")
        elif kind in ("runtime.closed", "runtime.stopped"):
            closed = True
        elif kind == "focus.acquired":
            focus = True
        elif kind == "focus.yielded":
            focus = False
        elif kind == "inbox.ingested":
            for item in detail.get("entries", []):
                inputs[item["input"]] = known(item.get("source_type"), SOURCES, "unknown")
        elif kind in ("compute.reserved", "compute.started", "input.presented", "compute.terminal",
                      "compute.unknown", "compute.reconciled"):
            for item in detail.get("units", []):
                request = item["request"]
                requests.add(request)
                if kind in ("compute.terminal", "compute.unknown", "compute.reconciled"):
                    pending.discard(request)
                else:
                    pending.add(request)
                if kind != "input.presented" or request in delivered:
                    continue
                counts = dict.fromkeys(SOURCES, 0)
                for key in dict.fromkeys(detail.get("inputs", [])):
                    counts[inputs.get(key, "unknown")] += 1
                for source in SOURCES:
                    sources[source] += counts[source]
                delivered.add(request)
                last_presented = request
                latest_input = dict(at=at, sources=counts, pending=True)
                recent.append(dict(kind="input", at=at, count=sum(counts.values())))
            if latest_input is not None:
                latest_input["pending"] = last_presented in pending
        elif kind in ("action.dispatching", "action.terminal", "action.rejected", "action.unknown", "action.reconciled"):
            for item in detail.get("actions", []):
                action = item["action"]
                if kind == "action.dispatching":
                    jobs.add(action)
                    continue
                jobs.discard(action)
                state = known(item.get("state"), RESULTS, "unknown")
                finished += int(kind == "action.terminal" and state == "finished")
                failed += int(kind == "action.terminal" and state == "failed")
                latest_action = dict(kind="action", at=at, state=state,
                                     capability=known(item.get("capability"), CAPABILITIES))
                recent.append(latest_action)
        elif kind in ("workspace.selected", "workspace.broadcast"):
            concerned += sum(known(item.get("kind"), CARE) == "common_care_concern"
                             for item in detail.get("elected", {}).values())

    phase = ("closed" if closed else "expired" if now >= until else "waiting" if not opened
             else "tool" if jobs else "request" if pending else "activity" if focus else "idle")
    return dict(sampled_at=now, last_at=last_at, phase=phase, requests=len(requests), delivered=len(delivered),
                sources=sources, care_concern_selections=concerned, finished=finished, failed=failed,
                input=latest_input, action=latest_action, recent=recent[-8:])


def mounted_snapshot():
    try:
        contract = json.loads(read_mounted(CONTRACT, 8192))
        raw = read_mounted(TRACE, TRACE_LIMIT)
        # A writer may still be appending the last line. Only use complete events.
        records = (json.loads(line) for line in raw.split(b"\n")[:-1] if line)
        return summarize(contract, records, int(time.time() * 1000))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {"phase": "unavailable"}
