"""Controller CPU and optionally the cost of children collected during a window."""

import resource
import time


def reaped_ns():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((usage.ru_utime + usage.ru_stime) * 1_000_000_000)


class ProcessCPU:
    MIN_NS = 250_000_000
    MAX_NS = 2_000_000_000

    def __init__(self, epoch, *, include_children=False):
        self.epoch = epoch
        self.include_children = include_children
        self.anchor = self.sample()
        self.latest = None

    def sample(self):
        return time.monotonic_ns(), time.process_time_ns(), reaped_ns() if self.include_children else 0

    def poll(self, now):
        wall, cpu, children = self.sample()
        elapsed, used, collected = wall - self.anchor[0], cpu - self.anchor[1], children - self.anchor[2]
        if 0 <= elapsed < self.MIN_NS:
            return self.latest
        self.anchor = wall, cpu, children
        if not self.MIN_NS <= elapsed <= self.MAX_NS or used < 0 or collected < 0:
            self.latest = None
        else:
            mode = "reaped-cpu" if self.include_children else "self-cpu"
            self.latest = dict(id=f"{mode}:{self.epoch}:{wall}", origin="controller_process",
                               at=now, process_cpu_ns=used, wall_ns=elapsed,
                               cpu_busy_pct=min(100, round(100 * (used + collected) / elapsed)))
            if self.include_children:
                self.latest.update(origin="controller_and_reaped", reaped_cpu_ns=collected)
        return self.latest
