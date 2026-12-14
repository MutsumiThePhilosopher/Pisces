"""Forecast filesystem and memory pressure before optional local study."""

from collections import deque
from pathlib import Path
import shutil
import time


class StudyReserve:
    def __init__(self, path, reserve_bytes):
        if type(reserve_bytes) is not int or reserve_bytes <= 0:
            raise ValueError("expected a positive study reserve")
        self.path = path
        self.reserve = reserve_bytes
        self.margin = min(64*2**20, max(1, reserve_bytes//10))
        self.samples = deque(maxlen=11)
        self.paused = False
        self.recovery = 0
        self.latest = None

    def measure(self):
        return shutil.disk_usage(self.path).free

    def poll(self, *, admission=False):
        now = time.monotonic()
        cached = bool(self.samples) and 0 <= now-self.samples[-1][0] < 1
        if cached and (not admission or self.paused):
            return self.latest
        try:
            free = self.measure()
        except (OSError, ValueError):
            free = None
        # Reuse the measured trend but start the projection at the fresh
        # reading. Do not extrapolate a subsecond burst over a full minute.
        if cached and free is not None and free > self.reserve:
            projected = self.latest["projected_free_60s"]
            if projected is not None:
                depletion = self.latest["free_bytes"] - projected
                projected = free - depletion
            return self._evaluate(free, projected)
        return self.observe(now, free)

    def observe(self, now, free):
        if self.samples and not 1 <= now-self.samples[-1][0] <= 5:
            self.samples.clear()
            self.recovery = 0
        projected = None
        if free is None:
            self.samples.clear()
        else:
            self.samples.append((now, free))
            start, initial = self.samples[0]
            if now-start >= 2:
                rate = max(0, initial-free) / (now-start)
                projected = free-round(60*rate)
        return self._evaluate(free, projected)

    def _evaluate(self, free, projected):
        if free is None:
            reason = "measurement_unavailable"
        elif free <= self.reserve:
            reason = "reserve_reached"
        elif projected is not None and projected <= self.reserve:
            reason = "projected_shortfall"
        elif projected is None and free < self.reserve+self.margin:
            reason = "insufficient_history"
        else:
            reason = "clear"
        if reason != "clear":
            self.paused = True
            self.recovery = 0
        elif self.paused:
            safe = projected is not None and projected >= self.reserve+self.margin
            self.recovery = self.recovery+1 if safe else 0
            if self.recovery >= 2:
                self.paused = False
            else:
                reason = "waiting_for_recovery"
        self.latest = dict(free_bytes=free, projected_free_60s=projected, reserve_bytes=self.reserve,
                           reason=reason, pause_study=self.paused)
        return self.latest


def amount(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError("bad counter")
    return int(value)


def memory_headroom(proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    """Conservative Linux estimate, including each visible cgroup v2 ancestor."""
    fields = [line.split() for line in (proc/"meminfo").read_text().splitlines()
              if line.startswith("MemAvailable:")]
    if len(fields) != 1 or len(fields[0]) != 3 or fields[0][2] != "kB":
        raise ValueError("missing MemAvailable")
    available = amount(fields[0][1])*1024
    paths = [line[3:] for line in (proc/"self/cgroup").read_text().splitlines()
             if line.startswith("0::/")]
    if len(paths) != 1 or ".." in Path(paths[0]).parts:
        raise ValueError("unknown cgroup hierarchy")
    group = root / paths[0].lstrip("/")
    while True:
        limits = []
        for key in ("memory.max", "memory.high"):
            try:
                raw = (group/key).read_text().strip()
            except FileNotFoundError:
                # The global root of an unconfined hierarchy has no memory limits.
                if group == root and (root/"cgroup.controllers").is_file() and not (root/"memory.current").exists():
                    continue
                raise
            if raw != "max":
                limits.append(amount(raw))
        if limits:
            used = amount((group/"memory.current").read_text().strip())
            available = min(available, max(0, min(limits)-used))
        if group == root:
            return available
        group = group.parent


class MemoryReserve(StudyReserve):
    def __init__(self, reserve_bytes):
        super().__init__(None, reserve_bytes)

    def measure(self):
        return memory_headroom()


class StudyLimits:
    def __init__(self, path, disk_mib, memory_mib):
        self.guards = {}
        if disk_mib is not None:
            self.guards["study_reserve"] = StudyReserve(path, disk_mib*2**20)
        if memory_mib is not None:
            self.guards["study_memory"] = MemoryReserve(memory_mib*2**20)

    def poll(self, *, admission=False):
        readings = [guard.poll(admission=admission) for guard in self.guards.values()]
        return {"pause_study": any(row["pause_study"] for row in readings)}

    def status(self):
        return {key: guard.latest for key, guard in self.guards.items()}
