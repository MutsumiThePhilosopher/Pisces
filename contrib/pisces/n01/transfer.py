"""A new, offline relay evaluation with independent people and synchronization.

The generated truth, source indices and the frozen-view substitution are
confined to the application and evaluator. The agent sees ordinary Chinese
notices, timestamps, opaque capabilities and its own requested replies.
"""
from dataclasses import replace
from random import Random

from .encounters import History,Message,Request
from .idle_scene import Opening
from .relay_world import Visit,scenes
from .service import Status

ACTIVITIES = ("盆栽交换","修车讲堂","露营说明会","旧书市集","纪录片之夜","茶艺体验","观鸟活动",
              "英语角","版画展","模型交流会","划船课","民谣演出","素描训练","桌球赛","迎新晚会","陶笛排练")
NAMES = ("陈萌","高远","徐姐","阿冰","老戴","周淼","小唐","林珊","严老师","小黎","橙子","方可")
MESSAGES = ("电梯周五检修，请改走东侧楼梯。","订的纸周三送到。","电脑今晚会自动更新。",
            "别忘了周四还书。","会议室的空调修好了。")
ANNOUNCEMENTS = ("{a}这边通知大家，{d}见。","通知一下，{a}安排在{d}。","{d}是{a}的举办时间，组织者已确认。")
SPEECH = ("{p}跟我说，{a}好像在{d}。","{p}估计{a}是在{d}。","{a}应该是{d}，这是{p}听来的。")
UNSET = ("{a}通知说时间还没敲定。","{a}要等他们商量好才知道日期。")
QUESTIONS = (("还记得{a}刚开始安排在哪天吗？","第一次发通知时，{a}说好周几？"),
             ("想去{a}，现在应该哪天去？","{a}最近的公告写的是哪一天？"),
             ("按{p}先前的说法，{a}是周几？","{p}猜的{a}日期呢？"))


def opening(split,rng):
    if split!="transfer":
        raise ValueError("held relay only")
    groups = rng.sample(range(len(ACTIVITIES)),2)
    people = rng.sample(NAMES,2)
    events,queries = [],[]
    grants,shown = set(),set()
    for group,who in zip(groups,people,strict=True):
        name = ACTIVITIES[group]
        old = rng.randrange(7)
        new = (old+rng.randrange(1,7))%7
        latest = rng.choices((old,new,7),weights=(47,43,10))[0]
        hearsay = rng.choices((old,new if latest==7 else latest,rng.randrange(7)),weights=(2,5,2))[0]
        if rng.random()<.90:
            grants.add(group)
        if rng.random()<.54:
            shown.add(group)
        # The report may postdate the last bulletin. The person's own
        # statement remains different from what is confirmed.
        t1,t2 = sorted(rng.sample(range(1,18000),2))
        t3 = rng.randrange(t1+1,21600)
        for role,d,t in ((0,old,t1),(1,latest,t2),(2,hearsay,t3)):
            alternatives = SPEECH if role==2 else UNSET if d==7 else ANNOUNCEMENTS
            style = rng.randrange(len(alternatives))
            word = "" if d==7 else rng.choice(("周","周","星期"))+"一二三四五六日"[d]
            line = alternatives[style].format(a=name,p=who,d=word)
            events.append((t,Message(line,0,group,role,d,style)))
            queries.append(Request(rng.choice(QUESTIONS[role]).format(a=name,p=who),group,role))
    msg,unrelated = rng.sample(MESSAGES,2)
    events.append((rng.randrange(21600),Message(msg,0,-1,-1,-1,-1)))
    prev = 0
    chronological = []
    for tick,event in sorted(events,key=lambda x:x[0]):
        chronological.append(replace(event,dt=tick-prev))
        prev = tick
    timeline = History(tuple(groups),tuple(chronological))
    access = tuple(i for i,e in enumerate(chronological) if e.role!=1 or e.group in shown)
    allowed = tuple(chronological[i].group<0 or chronological[i].group in grants for i in access)
    return Opening(timeline,access,(),allowed,unrelated,tuple(queries))


def network(sequence):
    # A real local cache may remain on the older revision throughout
    # delayed synchronization. Opening a pane repeatedly won't refresh it.
    if sequence.phase=="normal":
        return sequence
    items = []
    for index,choices in zip(sequence.opening.access,sequence.services,strict=True):
        local,refresh = choices
        line = sequence.opening.scene.messages[index]
        if line.group>=0 and local.receipt.status==Status.RETURNED:
            role = 0 if sequence.phase=="delayed_sync" else 1
            j,entry = sequence.opening.scene.evidence(Request("",line.group,role))
            local = Visit(sequence.ids[j],replace(local.receipt,text=entry.visible))
        items.append((local,refresh))
    return replace(sequence,services=tuple(items))


def stream(seed,length):
    for variant in scenes(seed,length,split="transfer",factory=opening):
        # The application delivers the interval since the previous visible
        # event, including time spent while a bulletin was not delivered.
        rows = list(variant.opening.scene.messages)
        pending = 0
        for j,e in enumerate(rows):
            pending += e.dt
            if j in variant.opening.access:
                rows[j] = replace(e,dt=pending)
                pending = 0
        case = replace(variant.opening,scene=replace(variant.opening.scene,messages=tuple(rows)))
        yield network(replace(variant,opening=case,pause=variant.pause+pending))
