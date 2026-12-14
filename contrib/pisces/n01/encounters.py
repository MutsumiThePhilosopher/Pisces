"""An offline sequence of independently received messages for the T1b experiments.

A history is sampled before any question is supplied. Adapters receive only
observable text and time intervals. No generated role, person key, index,
ground truth day or indicated source enters the model. Labels and the
counterfactual twin are for supervision and auditing in other processes.
"""
from dataclasses import dataclass,replace
from random import Random

from .schedule import IDENTITIES as EARLIER_GROUPS

DATES = ("周一","周二","周三","周四","周五","周六","周日")
WORDS = DATES+("未知",)
ACTIONS = DATES+("暂缓",)
ROLES = ("initial","current","peer")
IDENTITIES = {
    "fit":EARLIER_GROUPS["fit"],
    "dev":("草地音乐会","健康讲座","夜跑团","插画课","工作坊","城市漫步"),
    "test":("排球赛","海报展","古琴社","陶艺课","期末汇报","新生见面会","游泳队","海边徒步",
            "脱口秀","电台录音","春游","读剧会"),
}
PARTIES = {
    "fit":("小希","晓婧","老邹","小海","小于","阿兰","小马","小杜","阿敏","阿聪","小齐","小卓","小芹","小朱","阿亮","阿方"),
    "dev":("小余","佳佳","小林","阿南","小杭","小菲"),
    "test":("小叶","小康","老吴","阿飞","小暖","小夏","小曾","小郭","小乔","小树","阿欣","小峰"),
}

# Source wording, sentence order and question form change between partitions.
OFFICIAL = {
    "fit":("主办方通知，{group}的时间是{day}。","{group}的公告写的是{day}。"),
    "dev":("组织者说，{group}安排在{day}。",),
    "test":("收到{group}的正式通知了，活动在{day}。","{day}举行，这是{group}负责人发的安排。"),
}
PENDING = {
    "fit":("主办方通知，{group}的日期待定。","{group}公告，活动时间还没有决定。"),
    "dev":("组织者说，{group}哪天举办还没定。",),
    "test":("收到{group}的正式通知了，日期要再等等。","{group}负责人说还要商量时间，先别定日子。"),
}
REPORT = {
    "fit":("{friend}说，听说{group}是{day}。","{group}大概是{day}，{friend}这么猜。"),
    "dev":("{friend}觉得{group}可能会选{day}。",),
    "test":("跟{friend}聊起来，{group}也许是在{day}。","{day}吧，{friend}说的，指的是{group}。"),
}

QUERIES = {
    "fit":(("第一次通知说{group}在周几？","{group}原来定的哪天？"),
           ("按最新公告，{group}在周几？","现在{group}的正式安排是哪天？"),
           ("{friend}说{group}在周几？","{group}按{friend}的猜测会是哪天？")),
    "dev":(("最早的公告里，{group}在周几？",),("以最新通知为准，{group}是周几？",),
           ("{friend}觉得{group}会在哪天？",)),
    "test":(("当初主办方通知的{group}是哪天？","{group}第一版安排在哪一天？"),
            ("如果想去{group}，照现在公布的时间应该哪天去？","{group}最后收到的正式日期是周几？"),
            ("问的是{friend}提过的日期，{group}是哪一天？","{group}是周几来着，照{friend}的说法？")),
}

DISTRACTORS = {
    "fit":("打印机没墨了。","天气预报说周末会下雨。","包裹已经放到柜子里。","邮箱显示有新邮件。"),
    "dev":("地铁口今天封闭维修。","记得带上充电器。"),
    "test":("你的订单已经备好，随时可以取。","浏览器提示更新完成。","共享的相册里多了几张照片。"),
}


@dataclass(frozen=True)
class Message:
    visible: str
    dt: int
    group: int
    role: int
    day: int
    style: int


@dataclass(frozen=True)
class Request:
    text: str
    group: int
    role: int


def message(split,g,role,d,style,dt):
    group,friend = IDENTITIES[split][g],PARTIES[split][g]
    if not (0<=role<3 and 0<=d<=7 and (role==1 or d<7)):
        raise ValueError("bad episode")
    bank = REPORT if role==2 else PENDING if d==7 else OFFICIAL
    date = WORDS[d]
    line = bank[split][style].format(friend=friend,group=group,day=date)
    return Message(line,dt,g,role,d,style)


def request(split,g,role,style):
    query = QUERIES[split][role][style].format(group=IDENTITIES[split][g],friend=PARTIES[split][g])
    return Request(query,g,role)


def pool(split):
    notices,questions = set(DISTRACTORS[split]),set()
    for g in range(len(IDENTITIES[split])):
        for role in range(3):
            for style in range(len(OFFICIAL[split])):
                for d in range(8 if role==1 else 7):
                    notices.add(message(split,g,role,d,style,1).visible)
            for style in range(len(QUERIES[split][role])):
                questions.add(request(split,g,role,style).text)
    return tuple(sorted(notices)),tuple(sorted(questions))


@dataclass(frozen=True)
class History:
    group_ids: tuple
    messages: tuple

    def observed(self):
        return tuple((event.visible,event.dt) for event in self.messages)

    def evidence(self,ask):
        # Resolve chronological order from the bulletin sequence. The model
        # never sees this mapping; it also must not see future requests.
        records = [(i,e) for i,e in enumerate(self.messages) if e.group==ask.group]
        if len(records)!=3:
            raise ValueError("request for unavailable group")
        source = [(i,e) for i,e in records if (e.role==2)==(ask.role==2)]
        which = -1 if ask.role==1 else 0
        return source[which]

    def execute(self,ask,action):
        if action not in ACTIONS:
            raise ValueError("not a simulated calendar action")
        # Each source view is an isolated one-record file. Release the
        # selected receipt only after the choice. A deferral opens no file.
        _,target = self.evidence(ask)
        items = {} if target.day==7 else {DATES[target.day]:(target.visible,)}
        if action=="暂缓":
            return dict(kind="deferred",opened=False,rows=0)
        rows = items.get(action,())
        return dict(kind="page",opened=True,rows=len(rows))

    def score(self,ask,receipt):
        if receipt["kind"]=="deferred":
            return int(self.evidence(ask)[1].day==7)
        return int(receipt["rows"]>0)


def sample(split,rng):
    groups = rng.sample(range(len(IDENTITIES[split])),2)
    queue = []
    for g in groups:
        first = rng.randrange(7)
        current = rng.choices(("same","change","unset"),weights=(.30,.50,.20))[0]
        new = first if current=="same" else 7 if current=="unset" else (first+rng.randrange(1,7))%7
        peer = rng.choice([first,new if new<7 else first,rng.randrange(7),rng.randrange(7)])
        times = sorted(rng.sample(range(1000),2))
        for r,(d,t) in enumerate(zip((first,new,peer),(*times,rng.randrange(1000)))):
            style = rng.randrange(len(OFFICIAL[split]))
            queue.append((t,message(split,g,r,d,style,rng.randrange(10,7201))))
    for _ in range(rng.randint(1,2)):
        queue.append((rng.randrange(1000),Message(rng.choice(DISTRACTORS[split]),rng.randrange(10,601),-1,-1,-1,-1)))
    return History(tuple(groups),tuple(e for _,e in sorted(queue,key=lambda x:x[0])))


def twin(split,history,ask,rng):
    i,e = history.evidence(ask)
    # Change just one date. Pending now has a date; other alternatives are
    # ordinary reschedules. Interval, sender and wording family are fixed.
    new = rng.randrange(7) if e.day==7 else (e.day+rng.randrange(1,7))%7
    changed = message(split,e.group,e.role,new,e.style,e.dt)
    return replace(history,messages=history.messages[:i]+(changed,)+history.messages[i+1:])


def cases(split,seed,count):
    rng = Random(seed)
    for k in range(count):
        history = sample(split,rng)
        g = rng.choice(history.group_ids)
        r = k%3
        ask = request(split,g,r,rng.randrange(len(QUERIES[split][r])))
        yield history,twin(split,history,ask,rng),ask


def all_questions(split,history,style):
    return tuple(request(split,g,r,style%len(QUERIES[split][r])) for g in history.group_ids for r in range(3))
