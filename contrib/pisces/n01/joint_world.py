"""Examiner for a single shared-file and calendar activity.

This module is not imported by the resident. Only the selected file
contents, actual search receipts and later questions cross the boundary.
All files belong to the temporary exercise. No user directory is searched.
"""
from dataclasses import dataclass,replace
from random import Random

from . import encounters,investigation
from .discovery_room import window
from .discovery_tools import Folder,Probe
from .relay_world import Calendar


# Wording of the ordinary notices follows the original regression set.
# Reading receipts, status cues and late questions are additional here.
OPEN = {
    "fit":("共享目录里刚放了{g}的新通知。","收到附件，是关于{g}的最新安排。",
           "{g}有新公告，请查看文件。"),
    "dev":("{g}的日期有个新文件。",),
    "test":("刚共享了{g}的一份时间表。","有一份关于{g}的日程附件，记得看看。")}
COPY = {
    "fit":("共享目录里是{g}旧通知的备份。","{g}附件重发，内容没有变动。",
           "这是{g}以前的文件，日期照旧。"),
    "dev":("{g}的旧公告又收到了。",),
    "test":("转存了一份{g}原样的安排。","{g}日程再次上传，还是原来的版本。")}
SEEN = {
    "fit":("{p}已读了新的安排。","{p}打开了群里的日程。","{p}刚看完通知。",
           "{p}已经看过这份安排了。","{p}读完了新文件。"),
    "dev":("{p}已查看新的日程。",),
    "test":("{p}说新通知自己已经看了。","新附件显示{p}已读。")}
MISSED = {
    "fit":("{p}还未读新的安排。","{p}没打开群里的日程。","{p}没看那条通知。",
           "{p}还没空看这份安排。","{p}等下再读新文件。"),
    "dev":("{p}未查看新的日程。",),
    "test":("{p}说新通知自己还没看。","新附件显示{p}未读。")}
BELIEF = {
    "fit":("{p}以为{g}是周几？","按{p}知道的消息，{g}是哪天？",
           "{g}，{p}目前会在哪天去？"),
    "dev":("{p}觉得{g}在哪天？",),
    "test":("照{p}看到的消息，{g}该哪天去？","{g}在周几，问的是{p}现在的想法。")}
LABELS = ("first","present","person_a","person_b","other")
TYPES = ("ordinary","forward","offline","interrupt","withdraw","expired")


def person(split,rng):
    if split=="fit":
        names = "赵钱孙李周吴郑王杨许冉余顾项齐唐沈姚卓顾蔡杜鲁夏林杨陈许汪卢贺"
        tail = "琪晓语茜钰哲娜宇宙方辰彤博进棋玲江山歌琪洁晨乐豪画帆月书静轩宁星河"
        return rng.choice(names)+"".join(rng.choices(tail,k=rng.choice((1,2))))
    return rng.choice(encounters.PARTIES[split])


@dataclass(frozen=True)
class Story:
    before: tuple
    pointer: int
    attachment: str
    after: tuple
    prompts: tuple
    focus: int
    old: int
    last: int
    other: int
    reader: int
    kind: str
    copy: bool
    original: int
    offset: int
    actors: tuple
    ids: tuple
    elapsed: tuple
    order: tuple
    witness_forms: tuple

    def facts(self):
        return (self.old,self.last,self.last if self.reader==0 else self.old,
                self.last if self.reader==1 else self.old,self.other)

    def sources(self,available):
        # Training targets refer to retained, visible sources only.
        initial = self.original
        latest = len(self.before) if available else initial
        return (initial,latest,latest if self.reader==0 else initial,
                latest if self.reader==1 else initial,self.offset)

    def swap(self):
        # Same names, same order, same event times. Only who read changes.
        return replace(self,reader=1-self.reader,after=self.witness_forms[1-self.reader])


def story(split,seed,kind=None):
    rng = Random(seed+831748)
    a,b = rng.sample(range(len(encounters.IDENTITIES[split])),2)
    group = encounters.IDENTITIES[split][a]
    people = []
    while len(people)<2:
        name = person(split,rng)
        if name not in people:
            people.append(name)
    mode = kind or rng.choices(TYPES,weights=(62,8,6,12,8,4))[0]
    if mode not in TYPES:
        raise ValueError("unknown interruption")
    old,other = rng.randrange(7),rng.randrange(7)
    copy = rng.random()<.23
    new = rng.choices([old,(old+rng.randint(1,6))%7,7],weights=(21,68,11))[0]
    last = old if copy else new
    reader = rng.randrange(2)
    style = lambda: rng.randrange(len(encounters.OFFICIAL[split]))
    msg = lambda group,role,d:encounters.message(split,group,role,d,style(),0).visible
    ask = lambda group,role:encounters.request(split,group,role,style()).text
    first = msg(a,0,old)
    second = msg(b,0,other)
    current = msg(a,1,last)
    arrival = rng.choice((COPY if copy else OPEN)[split]).format(g=group)
    earlier = [first,second]
    if rng.random()<.6:
        earlier.append(rng.choice(encounters.DISTRACTORS[split]))
    rng.shuffle(earlier)
    # The file hint can be followed by a line from an unrelated window.
    pos = rng.randint(earlier.index(first)+1,len(earlier))
    earlier.insert(pos,arrival)
    order = rng.sample((0,1),2)
    wording = [rng.randrange(len(SEEN[split])) for _ in order]
    reports = tuple(tuple((SEEN if i==seen else MISSED)[split][wording[i]].format(p=people[i])
                          for i in order) for seen in range(2))
    prompts = (ask(a,0),ask(a,1),*(rng.choice(BELIEF[split]).format(p=p,g=group) for p in people),ask(b,1))
    ids = tuple(rng.sample(range(1,2**47),8))
    gaps = tuple(rng.randint(1,1800) for _ in ids)
    return Story(tuple(earlier),pos,current,reports[reader],prompts,rng.randrange(5),
                 old,last,other,reader,mode,copy,earlier.index(first),earlier.index(second),
                 tuple(people),ids,gaps,tuple(order),reports)


def file_history(split,seed,transfer=False):
    if transfer:
        return window(split,Random(seed),"transfer")
    return investigation.face(seed,split)

class Cabinet:
    """A temporary file instance. Failed searches never deliver file contents."""

    def __init__(self,story,item,index):
        if not 0<=index<6:
            raise ValueError("one pair of visible search expressions")
        self.scene = story
        self.items = item.future[2*index:2*index+2]
        if self.items[0].target!=self.items[1].target:
            raise ValueError("expected the same goal in both methods")
        self.live = item.live
        self.area = Folder()
        self.target = self.area.path/self.items[0].target
        self.target.parent.mkdir(exist_ok=True,parents=True)
        self.target.write_text(story.before[story.original] if story.kind=="interrupt"
                               else story.attachment,encoding="utf-8")
        self.used = self.looked = self.handed_over = False
        self.saw = set()

    def probe(self,q):
        if (self.used or self.looked or type(q) is not Probe or
                q.target==self.items[0].target):
            raise PermissionError("one prior probe about a different file")
        self.used = True
        with Folder() as rehearsal:
            return rehearsal.contains(q,self.live)

    def open(self,choice):
        if self.looked or type(choice)!=int or choice not in (0,1):
            raise PermissionError("not an available lookup")
        self.looked = True
        if self.scene.kind=="offline":
            return None,None
        success = self.area.contains(self.items[choice],self.live)
        return success,self.target.read_text(encoding="utf-8") if success else None

    def post(self):
        if self.handed_over:
            raise ValueError("only one change")
        self.handed_over = True
        if self.scene.kind=="interrupt":
            self.target.write_text(self.scene.attachment,encoding="utf-8")
        if self.scene.kind in ("interrupt","forward"):
            return self.target.read_text(encoding="utf-8")

    def readership(self):
        if not self.handed_over or self.saw:
            raise ValueError("expected a single reading after delivery")
        # The other actor opens their own copy independent of local access.
        if self.target.read_text(encoding="utf-8")!=self.scene.attachment:
            raise ValueError("the announced content did not reach its reader")
        self.saw.add(self.scene.reader)
        return self.scene.after

    def confirm(self):
        if self.saw!={self.scene.reader}:
            raise ValueError("unverified participant timeline")
        return self.scene.facts()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.area.__exit__(*exc)


@dataclass(frozen=True)
class Pages:
    date: int

    def truth(self):
        return (self.date,7)


def execute(db,expected,page,permitted):
    if not isinstance(db,Calendar):
        raise TypeError("the ordinary isolated calendar is required")
    db.load(Pages(expected))
    return db.execute(0,page,permitted=permitted)
