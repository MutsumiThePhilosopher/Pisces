"""Measurements and bounded forecasts. A pressure estimate is never a sensor reading."""
from dataclasses import asdict,dataclass
import math
from pathlib import Path
import resource
import shutil
import time

from study_reserve import memory_headroom
from .basis import name,timepoint


MIB = 1024**2
VERSION = "function-maintenance/1"
ACTIVITIES = {"WAIT","REST","OBSERVE","CHECK","CONSOLIDATE","RESEARCH","TASK","MAINTAIN"}


def amount(x):
    return type(x) in (int,float) and math.isfinite(x) and x>=0


@dataclass(frozen=True)
class InteroceptionEvent:
    metric: str
    scope: str
    unit: str
    value: float|None
    observed_us: int
    kind: str = "measured"
    coverage: float = 1.
    error: float|None = None
    source: str = VERSION
    action_id: str|None = None
    refs: tuple = ()

    def __post_init__(self):
        for key in (self.metric,self.scope,self.unit,self.source,*self.refs):
            name(key)
        timepoint(self.observed_us)
        if self.action_id is not None:
            name(self.action_id)
        if (self.kind not in ("measured","inferred","simulated") or not amount(self.coverage)
                or self.coverage>1 or (self.value is None)!=(self.coverage==0)
                or self.value is not None and not amount(self.value)
                or self.error is not None and not amount(self.error)
                or self.kind=="inferred" and not self.refs):
            raise ValueError("invalid reading or unsupported inference")


@dataclass(frozen=True)
class Cost:
    elapsed: float
    controller: float
    reaped: float

    def __post_init__(self):
        if not all(amount(v) for v in (self.elapsed,self.controller,self.reaped)):
            raise ValueError("invalid real resource cost")

    @staticmethod
    def start():
        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        return Cost(time.monotonic(),time.process_time(),used.ru_utime+used.ru_stime)

    def until_now(self):
        end = self.start()
        return Cost(end.elapsed-self.elapsed,end.controller-self.controller,end.reaped-self.reaped)


def counter(probe):
    try:
        value = probe()
        return value if amount(value) else None
    except (ValueError,OSError,IndexError):
        return None


def resources(root):
    """Local only. Cgroup headroom counts file cache as used. Never infer GPU billing from CPU."""
    now = time.time_ns()//1000
    def measure(metric,scope,unit,probe):
        value = counter(probe)
        return InteroceptionEvent(metric,scope,unit,value,now,coverage=float(value is not None))
    return [measure("free","working-volume","bytes",lambda:shutil.disk_usage(root).free),
            measure("headroom","memory-cgroup","bytes",memory_headroom),
            measure("uptime","local-host","seconds",lambda:float(Path("/proc/uptime").read_text().split()[0])),
            measure("cpu","observer","seconds",time.process_time),
            measure("child-cpu","observer-reaped","seconds",lambda:Cost.start().reaped)]


def forecast(rows,floor,horizon):
    """Finite empirical rate envelope. No samples from another clock, source, or simulation."""
    if not rows or not amount(floor) or not amount(horizon) or horizon==0:
        raise ValueError("a horizon and contemporaneous readings are required")
    last = rows[-1]
    if any((x.metric,x.kind,x.unit,x.scope,x.source)!=(last.metric,"measured",last.unit,last.scope,last.source)
           for x in rows):
        raise ValueError("do not mix domains or units in a measured forecast")
    valid = []
    for i,row in enumerate(rows):
        if i:
            dt = (row.observed_us-rows[i-1].observed_us)/1e6
            if dt<=0:
                raise ValueError("non-forward sampling")
            if dt>max(60.,horizon):
                valid.clear()
        if row.coverage<1:
            valid.clear()
            continue
        if i and rows[i-1].coverage==1 and dt<=max(60.,horizon):
            valid.append((row.value-rows[i-1].value)/dt)
    state = dict(floor=floor,horizon=horizon,steps=len(valid),unit=last.unit,kind="inferred",
                 coverage=last.coverage,source=VERSION,at=last.observed_us)
    if last.value is None:
        return dict(**state,status="missing",fraction=None,worst=None)
    if last.value<=floor:
        return dict(**state,status="below_floor",fraction=1.,worst=last.value)
    if len(valid)<2:
        return dict(**state,status="short_history",fraction=None,worst=None)
    endpoints = [max(0,last.value+horizon*v) for v in valid]
    fraction = sum(x<=floor for x in endpoints)/len(endpoints)
    return dict(**state,status="exposed" if fraction else "within_range",
                fraction=fraction,worst=min(endpoints))


def admission(observed,minimum):
    for (metric,scope,unit),required in minimum.items():
        if not amount(required):
            raise ValueError("invalid reserve")
        values = [x for x in observed if (x.metric,x.scope,x.unit)==(metric,scope,unit)
                  and x.kind=="measured"]
        if not values:
            return "missing"
        latest = max(values,key=lambda x:x.observed_us)
        if latest.coverage<1:
            return "missing"
        if latest.value<=required:
            return "reserve"
    return "admit"


def encoded(rows):
    return [asdict(x) for x in rows]
