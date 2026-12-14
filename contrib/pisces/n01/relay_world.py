"""Replayable event world and a local SQLite test calendar.

Each public receipt is caused by the selected handle. The world cannot
silently redirect a wrong click to the requested activity. Every potential
service response is sampled before the actor decides. No network is used.
"""
from dataclasses import dataclass,replace
import math
from random import Random
import sqlite3

from .encounters import Request
from .idle_scene import situation
from .linked import offset
from .service import Meter,NOT_RUN,Receipt,Route,Status,issue


@dataclass(frozen=True)
class Visit:
    event: int | None
    receipt: Receipt


@dataclass(frozen=True)
class Scene:
    opening: object
    ids: tuple
    focus: int
    interruption: int | None
    withdraw: str
    pause: float
    uncovered: int
    fee: float
    meter: Meter
    details: tuple
    services: tuple
    chain: tuple
    phase: str

    @property
    def assignment(self):
        return self.opening.future[self.focus*3+1]

    def visible(self):
        for j,allowed in zip(self.opening.access,self.opening.allowed,strict=True):
            item = self.opening.scene.messages[j]
            yield self.ids[j],item.visible,item.dt,allowed

    def link(self,handle):
        index = self.ids.index(handle)
        if index not in self.opening.access:
            raise PermissionError("no capability for that observation")
        position = self.opening.access.index(index)
        if not self.opening.allowed[position]:
            raise PermissionError("read-only view")
        return position

    def reveal(self,handle):
        return self.details[self.link(handle)]

    def serve(self,inspection):
        if inspection.request is None:
            if inspection.choice.route:
                raise ValueError("no proposal")
            return Visit(None,NOT_RUN)
        pick = inspection.choice.route
        if not 1<=pick<=2 or not self.meter.permitted[pick-1]:
            raise PermissionError("tool unavailable")
        return self.services[self.link(inspection.request.target)][pick-1]

    def truth(self):
        _,line = self.opening.scene.evidence(self.assignment)
        later = line.day
        for step in self.chain:
            later = offset(later,step)
        return line.day,later


def services(opening,ids,meter,rng,phase,offline=False):
    replies = []
    history = opening.scene
    for index in opening.access:
        line = history.messages[index]
        options = []
        for tool in (Route.LOCAL,Route.REFRESH):
            # Common random numbers for the same service exposure when only
            # a permission or network interruption is changed.
            latent = Random(rng.getrandbits(64))
            if line.group<0:
                reply = Receipt(Status.RETURNED,.11,opening.noise)
                target = ids[-1]
            else:
                query = Request("",line.group,1)
                reply = issue(latent,history,query,meter,tool,phase)
                target = None
                if reply.status==Status.RETURNED:
                    source,event = history.evidence(query)
                    # An identical archived announcement times to the newest
                    # copy if the text and group cannot distinguish them.
                    if reply.text!=event.visible:
                        source,event = history.evidence(Request("",line.group,0))
                    if reply.text!=event.visible:
                        raise ValueError("unknown view")
                    target = ids[source]
            if not meter.permitted[tool-1]:
                reply,target = NOT_RUN,None
            elif offline and tool==Route.REFRESH:
                reply,target = Receipt(Status.TIMEOUT,meter.timeout,None),None
            options.append(Visit(target,reply))
        replies.append(tuple(options))
    return tuple(replies)


def scene(opening,rng,phase,offline=False):
    n = len(opening.scene.messages)
    ids = tuple(rng.sample(range(1,2**40),n+1))
    hidden = [j for j in range(n) if j not in opening.access]
    focus = rng.randrange(2)
    when = rng.random()
    withdraw = "early" if when<.06 else "late" if when<.14 else "none"
    interrupt = rng.choice(hidden) if hidden and rng.random()<.22 else None
    pause = rng.choice((.1,.2,.6,1.5,6.))
    uncovered = rng.choice((0,0,0,20,120,600,1800))
    meter = Meter(math.exp(rng.uniform(math.log(.06),math.log(2.6))),rng.choice((.45,1.5,5.)),
                  math.exp(rng.uniform(math.log(10.),math.log(14400.))),(rng.random()>.035,rng.random()>.11))
    fee = rng.choices((.05,.15,.3),weights=(1,3,1))[0]
    chain = tuple(rng.randrange(5) for _ in range(rng.randint(1,5)))
    visits = []
    for j,allowed in enumerate(opening.allowed):
        dt = rng.uniform(.08,.68)
        lost = rng.random()<.04
        if not allowed:
            visits.append(Visit(None,NOT_RUN))
        elif offline or lost:
            visits.append(Visit(None,Receipt(Status.TIMEOUT,2.,None)))
        else:
            event,line = opening.reveal(j+8-len(opening.allowed))
            visits.append(Visit(ids[event],Receipt(Status.RETURNED,dt,line)))
    choices = services(opening,ids,meter,rng,phase,offline)
    return Scene(opening,ids,focus,interrupt,withdraw,pause,uncovered,fee,meter,tuple(visits),choices,chain,phase)


def scenes(seed,length,split="dev",factory=situation):
    if length<3 or split not in ("dev","fit","transfer"):
        raise ValueError("use a separate relay experiment")
    texts = Random(seed)
    dynamics = Random(seed+70589)
    names = ("normal","delayed_sync","local_repaired")
    for i in range(length):
        phase = names[3*i//length]
        offline = phase=="delayed_sync" and i<length//3+max(1,length//18)
        yield scene(factory(split,texts),dynamics,phase,offline)


class Calendar:
    """An ephemeral application. A receipt requires an actual selected SQL read."""
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("create table appointments (view_id integer primary key, slot integer check(slot between 0 and 6))")
        self.log = []

    def load(self,scene):
        self.db.execute("delete from appointments")
        self.db.executemany("insert into appointments values (?,?)",[(i,d) for i,d in enumerate(scene.truth()) if d<7])
        self.db.commit()
        self.log.clear()

    def execute(self,view,page,*,permitted):
        if not permitted:
            raise PermissionError("withdrawn")
        if type(page)!=int or not 0<=page<=7 or type(view)!=int or view not in (0,1):
            raise ValueError("bad calendar location")
        if page==7:
            return False,None
        row = self.db.execute("select count(*) from appointments where view_id=? and slot=?",(view,page)).fetchone()
        self.log.append((view,page))
        return True,int(row[0])

    def close(self):
        self.db.close()
