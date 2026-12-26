"""Passive measurements. An unknown budget is never permission to spend."""
from __future__ import annotations

import json
import os
import time

from . import budget, probes
from .adapter import plain_file
from .codec import Rejected, canonical, native_time, number, parse, require
from .soma_cgroup import CPU_CEILING, CPU_QUOTA, METRICS as CGROUP_METRICS, resource_readings
from .store import rows, value

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
  id TEXT PRIMARY KEY, ts INTEGER, seq INTEGER, simulated INTEGER,
  readings TEXT, pressure TEXT);
CREATE INDEX IF NOT EXISTS sample_sequence ON samples(seq);
"""


def _read(path, limit):
    if path.resolve(strict=True) != path:
        return None
    with plain_file(path) as f:
        data = f.read(limit + 1)
    return data if len(data) <= limit else None


def usage(control):
    try:
        # The lab fixes the native ledger to its own disposable identity.
        ledger = _read(control.identity / "usage/llm.jsonl", 2**20)
        if ledger and ledger.endswith(b"\n"):
            calls = [parse(line) for line in ledger.splitlines()]
            if calls and all("in_tok" in a and "out_tok" in a for a in calls):
                return {"value": sum(number(a[k], integer=True) for a in calls
                                     for k in ("in_tok", "out_tok")),
                        "sensor": "llm.ledger.input_plus_output"}
    except (OSError, RuntimeError, TypeError, Rejected):
        pass
    return {"error": "unknown"}


def health(control):
    try:
        raw = _read(control.identity / ".shellm/run/llm_health.json", 16384)
        if raw:
            record = parse(raw)
            if type(record.get("ok")) is bool:
                return dict(sensor="llm.health", value="ok" if record["ok"] else "error",
                            at=native_time(record["ts"]))
    except (OSError, RuntimeError, KeyError, AttributeError, Rejected):
        pass
    return {"error": "unknown"}


def resource(runtime, metric):
    if metric in ("calls_used", "calls_remaining"):
        cap = budget.snapshot(runtime.control.directory)
        return (dict(value=cap[metric], sensor="adapter.reservations") if cap
                else {"error": "unknown"})
    if metric == "tokens_used":
        return usage(runtime.control)
    if metric == "error_count":
        count = value(runtime.db, "SELECT count(*) FROM steps WHERE kind='error' AND ts>=? "
                      "AND branch=?", (runtime.now()-3600000, runtime.control.root))
        return dict(value=count, sensor="trajectory.errors.last_hour")
    return probes.resource(runtime.control, metric)


def read(runtime):
    readings = {k: resource(runtime, k) for k in sorted(probes.METRICS)}
    readings["model"] = health(runtime.control)
    cap = budget.snapshot(runtime.control.directory)
    if cap:
        for k in ("calls_limit", "max_output", "paused", "expired"):
            readings[k] = dict(value=cap[k], sensor="adapter.cap")
    else:
        readings["calls_limit"] = {"error": "unknown"}
    n = value(runtime.db, "SELECT count(*) FROM faults")
    readings["faults"] = dict(value=n, sensor="projection.validation")
    return readings


def pressure(readings, cfg):
    val = {k: r.get("value") for k, r in readings.items()}
    if val.get("paused") or val.get("expired") or val.get("calls_remaining") == 0:
        return "blocked"
    if ((val.get("calls_remaining") is not None and val["calls_remaining"] <= cfg["low_calls"])
            or (val.get("free_bytes") is not None and val["free_bytes"] <= cfg["disk_floor_bytes"])
            or val.get("model") == "error"):
        return "low"
    if val.get("calls_remaining") is None:
        return "unknown"
    return "normal"


def process_address_space():
    """Size and finite soft bound of the sampler's own virtual address space."""
    size = limit = None
    try:
        with open("/proc/self/statm", "rb") as statm:
            pages = int(statm.read(256).split()[0])
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages >= 0 and page_size > 0:
            size = pages * page_size
    except (IndexError, OSError, ValueError):
        pass
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_AS)
        if soft != resource.RLIM_INFINITY and soft >= 0:
            limit = soft
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    headroom = max(0, limit - size) if limit is not None and size is not None else None
    return {
        name: dict(value=amount, sensor=sensor) if amount is not None else {"error": "unknown"}
        for name, amount, sensor in (
            ("process_as_size", size, "linux.proc.statm"),
            ("process_as_limit", limit, "posix.rlimit_as.soft"),
            ("process_as_headroom", headroom, "process.as_headroom"),
        )
    }


def host_readings():
    """Bounded process and OS measurements, with the measurement scopes explicit."""
    readings = {}
    for metric, sensor, measure in (
        ("cpu_affinity", "process.sched_getaffinity", lambda: len(os.sched_getaffinity(0))),
        ("memory_available", "os.available_pages", lambda: os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")),
        ("load_one_minute", "os.loadavg", lambda: os.getloadavg()[0]),
    ):
        try:
            amount = measure()
            readings[metric] = dict(value=amount, sensor=sensor) if amount >= 0 else {"error": "unknown"}
        except (AttributeError, OSError, ValueError):
            readings[metric] = {"error": "unknown"}
    limits = resource_readings()
    affinity = readings["cpu_affinity"].get("value")
    quota = limits[CPU_QUOTA].get("value")
    ceiling = min(1000 * affinity, quota) if affinity is not None and quota is not None else None
    limits[CPU_CEILING] = (dict(value=ceiling, sensor="process.visible_cpu_ceiling")
                          if ceiling is not None else dict(error="unknown"))
    return {**readings, **process_address_space(), **limits}


def monotonic_ms():
    return time.monotonic_ns() // 1_000_000


def fresh(sample, now, elapsed, limit):
    """Require the wall and elapsed clocks to agree that a sample is current."""
    stamp = sample["readings"].get("sample_elapsed")
    if not isinstance(stamp, dict):
        return False
    at = stamp.get("value")
    return (stamp.get("sensor") == "os.monotonic" and type(at) is int
            and 0 <= elapsed - at <= limit and 0 <= now - sample["ts"] <= limit)


def sample(runtime, *, force=False, simulated=None, owner=None):
    if not runtime.sync():
        return None
    prev = latest(runtime.db)
    now = runtime.now()
    elapsed = monotonic_ms()
    # Read the gate on every boundary, even during the disk-sampling cooldown.
    if not force and prev and simulated is None and not prev["simulated"]:
        cap = budget.snapshot(runtime.control.directory)
        old = prev["readings"]
        if (fresh(prev, now, elapsed, runtime.cfg["sample_interval_seconds"] * 1000 - 1) and
                (owner is None or old.get("sample_owner", {}).get("value") == list(owner)) and
                all((cap or {}).get(k) == old.get(k, {}).get("value")
                    for k in ("calls_remaining", "paused", "expired"))):
            return prev["id"]
    readings = read(runtime)
    readings["sample_elapsed"] = dict(value=elapsed, sensor="os.monotonic")
    if owner is not None:
        readings.update(host_readings())
        readings["sample_owner"] = dict(value=list(owner), sensor="continuity.owner")
    if simulated is not None:
        # No model or CLI path accepts simulated input.
        for k, v in simulated.items():
            require(k in probes.METRICS or k in CGROUP_METRICS, "simulated_metric")
            if k in CGROUP_METRICS:
                require(v is None or type(v) is int and v >= 0, "simulated_cgroup_counter")
                if v is None:
                    readings[k] = {"error": "unknown"}
                    continue
            readings[k] = dict(value=number(v), sensor="simulation")
    return runtime.record("soma.sampled", "observer",
                          dict(simulated=simulated is not None, readings=readings,
                               pressure=pressure(readings, runtime.cfg)))


def apply(db, b, seq):
    p = b["payload"]
    db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?)",
               (b["event_id"], b["observed_at"], seq, p["simulated"],
                canonical(p["readings"]), p["pressure"]))


def latest(db):
    last = db.execute("SELECT * FROM samples ORDER BY seq DESC LIMIT 1").fetchone()
    if last:
        return dict(last, readings=json.loads(last["readings"]))


def by_ref(db, ref):
    row = db.execute("SELECT * FROM samples WHERE id=?", (ref,)).fetchone()
    if row:
        return dict(row, readings=json.loads(row["readings"]))
