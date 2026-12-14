"""Two people discuss the same two topics. Speakers are independent of topics.

A pair changes who said which of two things on one topic, retaining the
actual plans, wording frames, queries and temporal context. A statement
about a person's belief is not an observation of the objective situation.
Only the simulation and training loss have access to the attribution.
"""
from dataclasses import dataclass,replace
from random import Random

from .encounters import DATES,IDENTITIES,PARTIES
from .lessons import TEACHING
from .rival_practice import ANNOUNCEMENT,UNCERTAIN,RUMOR


PLANS = {
    "fit":ANNOUNCEMENT,
    "dev":("日历确认了，{g}安排在{d}。","{g}的主办方回复我了，定在{d}。"),
}
WAIT = {
    "fit":UNCERTAIN,
    "dev":("{g}何时举行还不清楚。","刚收到{g}的通知，时间尚未确定。"),
}
VIEWS = {
    "fit":RUMOR+("{p}跟我聊到{g}，他觉得应该是{d}。","按{p}的记忆，{g}约在{d}。",
                 "问起{g}，{p}给的答案是{d}。","{p}说自己以为{d}去{g}。"),
    "dev":("{p}记在本子上的{g}是{d}。","{g}么，{p}好像以为是{d}。"),
}
QUESTIONS = {
    "fit":tuple(tuple(triplet[k] for triplet in TEACHING) for k in range(3)),
    "dev":(("一开始{group}排在星期几？","最初那次，{group}说的是哪一天？"),
           ("刚刚确认的{group}是哪天？","按目前的消息，{group}是在周几？"),
           ("{friend}记的{group}是哪天？","{group}这事，{friend}说的日子呢？")),
}


@dataclass(frozen=True)
class Wording:
    topics: tuple
    names: tuple
    plans: tuple
    pending: tuple
    reports: tuple
    questions: tuple
    answers: tuple = DATES


def dialect(split):
    if split not in ("fit","dev"):
        raise ValueError("exercise and development language only")
    return Wording(IDENTITIES[split],PARTIES[split],PLANS[split],WAIT[split],
                   VIEWS[split],QUESTIONS[split])


@dataclass(frozen=True)
class Record:
    topic: int
    role: int
    value: int
    form: str
    dt: int

    def surface(self,topics,people,options):
        return self.form.format(g=topics[self.topic],p=people[self.role-2] if self.role>=2 else "",
                                d=options[self.value] if self.value<7 else "")


@dataclass(frozen=True)
class View:
    observations: tuple
    questions: tuple
    sources: tuple
    labels: tuple
    changed: tuple
    contradicts: tuple

    def disclose(self):
        return self.observations,self.questions


def episodes(vocabulary,seed,count):
    rng = Random(seed)
    if len(vocabulary.answers)!=7 or len(set(vocabulary.answers))!=7:
        raise ValueError("seven distinct possible destinations")
    for _ in range(count):
        topics = rng.sample(vocabulary.topics,2)
        people = rng.sample(vocabulary.names,2)
        records = []
        exchanged = rng.randrange(2)
        for g in range(2):
            original = rng.randrange(8)
            current = rng.choice([x for x in range(8) if x!=original])
            friends = rng.sample(range(7),2)
            for role,value in enumerate((original,current,*friends)):
                bank = vocabulary.reports if role>=2 else vocabulary.pending if value==7 else vocabulary.plans
                records.append(Record(g,role,value,rng.choice(bank),rng.choice([0,3,15,120,3600])))
        rng.shuffle(records)
        # Enforce only the causal order of the two actual plans. Their
        # order relative to any person's comments is free.
        def find(g,r):
            return next(j for j,s in enumerate(records) if s.topic==g and s.role==r)
        for g in range(2):
            a,b = find(g,0),find(g,1)
            if a>b:
                records[a],records[b] = records[b],records[a]
        views = [(g,r) for g in range(2) for r in range(4)]
        rng.shuffle(views)
        questions = tuple(rng.choice(vocabulary.questions[min(r,2)]).format(
            group=topics[g],friend=people[r-2] if r>=2 else "") for g,r in views)
        interesting = tuple(i for i,(g,r) in enumerate(views) if g==exchanged and r>=2)
        pair = []
        for branch in range(2):
            if branch:
                for i,entry in enumerate(records):
                    if entry.topic==exchanged and entry.role>=2:
                        records[i] = replace(entry,role=5-entry.role)
            observations = tuple((s.surface(topics,people,vocabulary.answers),s.dt) for s in records)
            pos = tuple(find(g,r) for g,r in views)
            truth = tuple(records[i].value for i in pos)
            conflict = tuple(r>=2 and truth[j]!=records[find(g,1)].value
                             for j,(g,r) in enumerate(views))
            pair.append(View(observations,questions,pos,truth,interesting,conflict))
        yield tuple(pair)
