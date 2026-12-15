"""Measured needs are opportunities for investigation, never additional privileges.

This is the explicit, non-learned starting policy. Resources are local and
bounded. It does not predict actual network or GPU costs. No reward on normal
termination, absent messages or user activity.
"""
from collections import deque
from dataclasses import asdict,dataclass
import math

from .physiology import MIB,admission,forecast
from .conjecture import digest


POLICY = "observation-budget/1"
BOUND = {("free","working-volume","bytes"):512*MIB,("headroom","memory-cgroup","bytes"):768*MIB}


@dataclass(frozen=True)
class Need:
    uid: str
    kind: str
    subject: str
    evidence: tuple
    at: float
    horizon: float
    pressure: float|None
    basis: str
    scope: str

    def wire(self):
        return asdict(self)


class Situation:
    """Derived from the current short history. Readings are never discarded on a decision."""
    def __init__(self):
        self.samples = {key:deque(maxlen=16) for key in BOUND}
        self.readings = deque(maxlen=16)
        self.hits = deque(maxlen=48)
        self.quiet = 0
        self.fresh = 0

    def update(self,uid,utc,vitals,reading,movement,elapsed,late,sensory=None):
        self.readings.append(uid)
        source = sensory or uid
        trends = {}
        needs = []
        def add(kind,subject,basis,pressure,refs,horizon=60):
            needs.append(Need(digest([uid,kind,subject]),kind,subject,refs,utc,horizon,pressure,
                              basis,POLICY).wire())
        for key,minimum in BOUND.items():
            value = next(x for x in vitals if (x.metric,x.scope,x.unit)==key)
            group = self.samples[key]
            if not late:
                group.append(value)
            v = forecast(list(group) if group else [value],minimum,60.)
            trends[key[0]] = v
            if not late and v["status"] in ("missing","below_floor","exposed"):
                add("regulation",key[1],v["status"],v["fraction"],tuple(self.readings)[-len(group):])
        signal = 0.
        fine = reading.get("fine")
        if fine:
            summary = fine["counts"]
            why = fine["reasons"]
            if why.get("nonreturn"):
                signal = .85
            elif why.get("unfamiliar_region"):
                signal = .95
            elif summary.get("novel"):
                # Timing alone does not settle appearance. Keep the first few
                # distinct views available even if their timing is easy.
                candidate = fine["focus"]
                signal = .72 if candidate and candidate["seen"]<=3 else .42
            elif why.get("timing"):
                signal = .48
            if summary.get("changed") and not fine["focus"]:
                signal = max(signal,.75)
        elif movement:
            seen = sum(abs(x-movement["x"])+abs(y-movement["y"])<.055 for x,y in self.hits)
            self.hits.append((movement["x"],movement["y"]))
            # Repeated change in the same small region is less useful as a cue.
            signal = min(1.,math.log1p(movement["contrast"])/10.)/(1+seen)**.5
        if reading["active"]:
            signal = max(.7,signal)
        if reading["covered"] is False:
            add("maintenance","sensory-coverage","incomplete",None,(source,))
        if signal>.55:
            add("learning","unspecified-change","novelty-only",None,(source,))
        if reading["covered"] and signal<=.55:
            self.quiet += elapsed
        else:
            self.quiet = 0.
        self.fresh += int(not late)
        permission = admission(vitals,BOUND)
        return dict(trends=trends,needs=needs,novelty=round(signal,5),quiet=round(self.quiet,3),
                    admission=permission,current=not late,policy=POLICY)

    def passive(self,state):
        """Paid low-rate acquisition continues through rest. There is no implicit research."""
        return "REST" if state["admission"]!="admit" or self.quiet>=30 else "WAIT"
