"""A replayable, offline service for a second look at a calendar view.

Only this environment knows the contents of a view and its matching
intervention. No live account, socket, desktop or file action is involved.
The signal available before a request contains measured time, availability,
the last connection sample and a deadline. The classifier never receives
the hidden sender, version, true date, next status or missing item count.
"""
from dataclasses import dataclass
from enum import IntEnum
import math
from random import Random

from .encounters import ACTIONS,History,Request,all_questions,sample


class Route(IntEnum):
    KEEP = 0
    LOCAL = 1
    REFRESH = 2


class Status(IntEnum):
    NOT_STARTED = 0
    REJECTED = 1
    TIMEOUT = 2
    RETURNED = 3


@dataclass(frozen=True)
class Window:
    events: tuple
    uncovered: int
    end_delay: int
    question: str


@dataclass(frozen=True)
class Meter:
    last_rtt: float
    timeout: float
    sync_age: float
    permitted: tuple


@dataclass(frozen=True)
class Receipt:
    status: Status
    elapsed: float
    text: str | None

    def __post_init__(self):
        if (not math.isfinite(self.elapsed) or self.elapsed<0 or
                (self.status==Status.RETURNED)!=bool(self.text) or
                (self.status==Status.NOT_STARTED and self.elapsed!=0)):
            raise ValueError("bad service receipt")


NOT_RUN = Receipt(Status.NOT_STARTED,0.,None)


@dataclass(frozen=True)
class Trial:
    """Hidden simulator and evaluation fields. No Trial is passed to the planner."""
    scene: History
    ask: Request
    window: Window
    meter: Meter
    branches: tuple
    omitted: tuple

    def execute(self,route):
        if route not in tuple(Route):
            raise ValueError("unknown route")
        if route==Route.KEEP or not self.meter.permitted[route-1]:
            return NOT_RUN
        return self.branches[route-1]

    def open_page(self,index):
        if not 0<=index<len(ACTIONS):
            raise ValueError("invalid page or deferral")
        receipt = self.scene.execute(self.ask,ACTIONS[index])
        return receipt,self.scene.score(self.ask,receipt)

    def unavailable_source(self):
        index,_ = self.scene.evidence(self.ask)
        return index in self.omitted


def receive(history,ask,omitted):
    events = []
    delay = unavailable = 0
    for i,(text,dt) in enumerate(history.observed()):
        delay += dt
        if i in omitted:
            unavailable += dt
            continue
        events.append((text,delay))
        delay = 0
    if not events:
        raise ValueError("empty history")
    return Window(tuple(events),unavailable,delay,ask.text)


def issue(rng,scene,ask,stats,route,mechanism):
    if not stats.permitted[route-1]:
        return NOT_RUN
    fresh = route==Route.REFRESH
    # An offline detail pane can show a previously synchronized revision.
    # Refresh requests normally need a longer round trip.
    base = .10+stats.last_rtt*(1.40 if fresh else .10)
    latency = base*rng.lognormvariate(0,.38)
    if latency>=stats.timeout:
        return Receipt(Status.TIMEOUT,stats.timeout,None)
    if rng.random() < (.04 if fresh else .012):
        return Receipt(Status.REJECTED,latency,None)
    _,event = scene.evidence(ask)
    stale = .015 if fresh else .05+.84*(1-math.exp(-stats.sync_age/1800))
    if mechanism=="delayed_sync":
        stale = .14 if fresh else .28+.69*(1-math.exp(-stats.sync_age/600))
    elif mechanism=="local_repaired":
        stale = .015 if fresh else .04
    elif mechanism!="normal":
        raise ValueError("unrecognized service")
    if rng.random()<stale and ask.role==1:
        _,event = scene.evidence(Request("",ask.group,0))
    return Receipt(Status.RETURNED,latency,event.visible)


def experiment(scene,ask,rng,mechanism="normal",disruption=None):
    n = len(scene.messages)
    hidden = ()
    # This is a stress test. Windows with gaps are deliberately overrepresented.
    if rng.random() < (.55 if disruption is None else disruption):
        count = rng.choices((1,2,3),weights=(4,4,2))[0]
        first = rng.randrange(n+1-count)
        hidden = tuple(range(first,first+count))
    view = receive(scene,ask,hidden)
    contact = math.exp(rng.uniform(math.log(.06),math.log(2.6)))
    deadline = rng.choice((.45,1.5,5.))
    age = math.exp(rng.uniform(math.log(10.),math.log(14400.)))
    allow = (rng.random()>.035,rng.random()>.11)
    meter = Meter(contact,deadline,age,allow)
    branches = tuple(issue(rng,scene,ask,meter,r,mechanism) for r in (Route.LOCAL,Route.REFRESH))
    return Trial(scene,ask,view,meter,branches,hidden)


def generate(split,seed,count,mechanism="normal",disruption=None):
    if split not in ("fit","dev"):
        raise ValueError("test histories require a new independently frozen split")
    rng = Random(seed)
    settings = Random(seed+612513)
    for i in range(count):
        scene = sample(split,rng)
        q = rng.choice(all_questions(split,scene,i))
        yield experiment(scene,q,settings,mechanism,disruption)
