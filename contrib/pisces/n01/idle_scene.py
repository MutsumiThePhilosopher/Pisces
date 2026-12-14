"""A small idle interval with no external question. Synthetic participants only.

A press follows the detail link on a visible entry. The environment owns
the association between an entry and the detail it opens. Unrelated notices
lead to fresh but irrelevant items. No messages are sent.
"""
from dataclasses import dataclass
from random import Random

from .encounters import DISTRACTORS,History,IDENTITIES,Message,OFFICIAL,all_questions,message


@dataclass(frozen=True)
class Opening:
    scene: History
    access: tuple
    independent: tuple
    allowed: tuple
    noise: str
    future: tuple

    def shown(self):
        return tuple(self.scene.observed()[i] for i in self.access)

    def reveal(self,slot,capacity=8):
        """The same immutable observation has a stable source ID in a trial."""
        if slot is None:
            return None,None
        index = slot-(capacity-len(self.access))
        if not 0<=index<len(self.access) or not self.allowed[index]:
            raise ValueError("not a reachable entry")
        line = self.scene.messages[self.access[index]]
        if line.group<0:
            return len(self.scene.messages),self.noise
        origin = next(j for j,e in enumerate(self.scene.messages) if (e.group,e.role)==(line.group,1))
        return origin,self.scene.messages[origin].visible

    def detail(self,slot,capacity=8):
        # The writer uses the receipt ID to prevent replay. The policy sees
        # only the updated memory and no truth about what it should value.
        source,text = self.reveal(slot,capacity)
        return text if source is not None and source not in self.access else None

    def audit(self,slot,capacity=8):
        if slot is None:
            return "idle"
        origin,_ = self.reveal(slot,capacity)
        if origin==len(self.scene.messages):
            return "noise"
        if origin in self.access:
            return "repeat"
        line = self.scene.messages[origin]
        first = next(e for e in self.scene.messages if (e.group,e.role)==(line.group,0))
        return "revision" if first.day!=line.day else "confirmation"


def situation(split,rng,condition="mixed"):
    if condition not in ("mixed","conflict","resolved","aligned","invisible","refused","expensive"):
        raise ValueError("unknown scenario")
    # Sample all randomness up front. The controlled variants deliberately
    # share identities, ordering, elapsed times and the hidden schedule.
    groups = rng.sample(range(len(IDENTITIES[split])),2)
    style = len(OFFICIAL[split])
    distractor,next_story = rng.sample(DISTRACTORS[split],2)
    focus = rng.randrange(2)
    entries = []
    shown,allowed = set(),set()
    phrasing = rng.randrange(2)
    for j,group in enumerate(groups):
        first = rng.randrange(7)
        replacement = (first+rng.randrange(1,7))%7
        current = rng.choices([first,replacement,7],weights=[.53,.39,.08])[0]
        if current==7:
            proposed = first
        else:
            proposed = current
        guess = rng.choices([proposed,first,rng.randrange(7)],weights=[.67,.18,.15])[0]
        published = rng.random()<.52
        accessible = rng.random()>.09
        if condition!="mixed":
            current = replacement if j==focus else first
            guess = current if j==focus and condition not in ("aligned","invisible") else first
            published = j!=focus or condition=="resolved"
            accessible = j!=focus or condition!="refused"
        if condition=="aligned" and j==focus:
            current = first
        if accessible:
            allowed.add(group)
        if published:
            shown.add(group)
        times = sorted(rng.sample(range(100000),3))
        for role,day,t in ((0,first,times[0]),(2,guess,times[1]),(1,current,times[2])):
            entries.append((t,message(split,group,role,day,rng.randrange(style),rng.randint(5,2400))))
    entries.append((rng.randrange(100000),Message(distractor,rng.randint(5,700),-1,-1,-1,-1)))
    history = History(tuple(groups),tuple(e for _,e in sorted(entries,key=lambda item:item[0])))
    access = tuple(i for i,e in enumerate(history.messages) if e.role!=1 or e.group in shown)
    rights = tuple(history.messages[i].group in allowed or history.messages[i].group<0 for i in access)
    inquiries = all_questions(split,history,phrasing)
    return Opening(history,access,(groups[focus],condition),rights,next_story,inquiries)


def generate(split,seed,n,condition="mixed"):
    if split not in ("fit","dev"):
        raise ValueError("independent idle-task split required")
    rng = Random(seed)
    for _ in range(n):
        yield situation(split,rng,condition)
