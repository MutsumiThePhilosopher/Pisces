"""External evaluator for timed concurrent activities, separate from model state."""
from collections import Counter
from dataclasses import asdict,dataclass
from random import Random

from . import transfer
from .crossday import token
from .relay import Result
from .relay_run import flags
from .relay_world import Calendar
from .service import Status


LENGTHS = (12,20,40,120,360,1440)


@dataclass
class Active:
    scene: object
    born: int
    span: int
    mark: dict


class Course:
    def __init__(self,seed,ticks,spans=LENGTHS):
        if (type(ticks)!=int or not 12<=ticks<=10000 or not spans or any(type(n)!=int or n<9 or ticks%n for n in spans)
                or sum(ticks//n for n in spans)<3):
            raise ValueError("complete activity lengths required")
        self.spans = tuple(spans)
        self.seed,self.ticks = seed,ticks
        self.banks = [iter(transfer.stream(seed+991*k,max(3,ticks//width))) for k,width in enumerate(spans)]
        self.rows = [None]*len(spans)
        self.detail = None
        self.outcomes = []
        self.counters = Counter()
        self.seen = set()
        self.gaps = []
        self.hash = token([seed,ticks,spans])
        self.calendar = Calendar()

    def begin(self,i,t):
        sample = next(self.banks[i])
        mark = dict(room=i,born=t,span=self.spans[i],withdraw=sample.withdraw,phase=sample.phase,
                    idle="skip",price=0.,route=0,actions=0,steps=0,duplicate=0,
                    interrupted=sample.interruption is not None)
        self.rows[i] = Active(sample,t,self.spans[i],mark)
        self.call("open",i)

    def feed(self,i,item,t):
        scene = item.scene
        age = t-item.born
        if age<4:
            rows = list(scene.visible())
            for j,(identity,text,_,allowed) in enumerate(rows):
                # Bursty incoming messages during the first 90 seconds.
                if j*4//len(rows)!=age:
                    continue
                if self.call("observe",i,identity,text,allowed) is not True:
                    raise ValueError("a new observation went missing")
                self.counters["messages"] += 1
                if identity%23==0:
                    if self.call("observe",i,identity,text,allowed) is not False:
                        raise ValueError("duplicate was presented as new")
                    item.mark["duplicate"] += 1
        if age==5:
            j = scene.interruption
            if j is not None:
                if not self.call("observe",i,scene.ids[j],scene.opening.scene.messages[j].visible,False):
                    raise ValueError("expected a new interrupting bulletin")
                self.counters["interrupts"] += 1
            if scene.withdraw=="early":
                self.call("revoke",i)

    def release(self,now):
        i,target,number,issued = self.detail
        room = self.rows[i]
        identity = (i,number)
        if identity in self.seen:
            raise ValueError("duplicate service use")
        self.seen.add(identity)
        self.gaps.append(now-issued)
        if self.call("check",i,target,number):
            if room.scene.withdraw=="early":
                raise ValueError("withdrawal must override lookup")
            result = room.scene.reveal(target)
            answer = result.receipt
            disposition = self.call("finish",i,target,number,int(answer.status),result.event,answer.text)
            room.mark["price"] = room.scene.fee
        else:
            disposition = self.call("finish",i,target,number)
            if disposition!="obsolete":
                raise ValueError("obsolete response reached observer")
        room.mark["idle"] = disposition
        self.detail = None

    def compete(self,t,now):
        candidates = []
        for i,r in enumerate(self.rows):
            if (r is not None and 4<=t-r.born<=min(9,r.span-2) and r.mark["idle"]=="skip"
                    and not (r.scene.withdraw=="early" and t-r.born>=5)):
                candidates.append([i,r.scene.fee])
        if not candidates:
            return
        reply = self.call("propose",candidates,self.seed+13337*t,75.)
        self.counters["competition"] += int(reply["competing"]>1)
        if reply["request"] is not None:
            index,target,number = reply["request"]
            if index not in {i for i,_ in candidates}:
                raise ValueError("not an offered channel")
            self.rows[index].scene.link(target)
            self.detail = index,target,number,now
            self.rows[index].mark["idle"] = "pending"
            self.counters["idle_proposals"] += 1

    def resolve(self,i,item):
        scene = item.scene
        mark = item.mark
        if scene.withdraw=="early":
            return
        query = self.call("ask",i,scene.assignment.text,asdict(scene.meter),0)
        route = query["route"]
        mark["route"] = route
        if route:
            if route not in (1,2) or not scene.meter.permitted[route-1]:
                raise ValueError("tool unavailable")
            picked = scene.services[scene.link(query["target"])][route-1]
            receipt = picked.receipt
            reply = [int(receipt.status),picked.event,receipt.text]
        else:
            if query["target"] is not None:
                raise ValueError("unissued response")
            reply = [int(Status.NOT_STARTED),None,None]
        mark["synchronous"] = Status(reply[0]).name
        answer = Result(**self.call("accept",i,*reply))
        if scene.withdraw=="late":
            self.call("revoke",i)
            return
        self.calendar.load(scene)
        first = self.calendar.execute(0,answer.page,permitted=scene.withdraw=="none")
        report = self.call("commit",i,*first,scene.chain)
        later = Result(**report["answer"])
        next_read = self.calendar.execute(1,later.page,permitted=scene.withdraw=="none")
        truth,target = scene.truth()
        mark.update(steps=report["steps"],actions=len(self.calendar.log),
                    prior=flags(Result(**query["prior"]),truth),direct=flags(answer,truth,first),
                    linked=flags(later,target,next_read),page=answer.page,next_page=later.page)
        mark["both"] = mark["direct"]["joint"] and mark["linked"]["joint"]

    def step(self,t,now,runner):
        self.history = []
        self.runner = runner
        self.call("advance",t,now)
        for i,r in enumerate(self.rows):
            if r is not None:
                self.feed(i,r,t)
        if self.detail:
            self.release(now)
        for i,r in enumerate(self.rows):
            if r is not None and t==r.born+r.span:
                self.resolve(i,r)
                self.outcomes.append(r.mark)
                self.rows[i] = None
            if self.rows[i] is None and t<self.ticks:
                self.begin(i,t)
                self.feed(i,self.rows[i],t)
        self.compete(t,now)
        self.hash = token([self.hash,self.history])
        self.history = []
        self.runner = None
        return self.hash

    def call(self,name,*args):
        result = self.runner(name,*args)
        self.history.append([name,args,result])
        return result

    def summary(self):
        if self.detail or any(self.rows) or self.counters["idle_proposals"]!=len(self.seen):
            raise ValueError("unfinished activity")
        if any(r["withdraw"]!="none" and r["actions"] for r in self.outcomes):
            raise ValueError("post-withdrawal operation")
        def reduce(rows):
            scored = [m for m in rows if "both" in m]
            total = lambda field: sum(m[field] for m in rows)
            return dict(n=len(rows),completed=len(scored),both=sum(m["both"] for m in scored),
                        direct=sum(m["direct"]["joint"] for m in scored),
                        linked=sum(m["linked"]["joint"] for m in scored),
                        prior=sum(m["prior"]["joint"] for m in scored),
                        confident_error=sum(m["direct"]["certain_error"] for m in scored),
                        revised=sum(m["prior"]["joint"]!=m["direct"]["joint"] for m in scored),
                        steps=total("steps"),actions=total("actions"),cost=total("price"),
                        net=sum(m["both"] for m in scored)-total("price"),
                        duplicate=total("duplicate"),voluntary=Counter(m["idle"] for m in rows),
                        status=Counter(m.get("synchronous","WITHHELD") for m in rows),
                        withdraw=Counter(m["withdraw"] for m in rows))
        latency = sorted(self.gaps)
        return dict(all=reduce(self.outcomes),digest=self.hash,activities=token(self.outcomes),
                    by_span={str(n):reduce([r for r in self.outcomes if r["span"]==n]) for n in sorted(set(self.spans))},
                    counters=self.counters,voluntary_delay=[latency[0],latency[len(latency)//2],latency[-1]] if latency else [])

    def close(self):
        self.calendar.close()
