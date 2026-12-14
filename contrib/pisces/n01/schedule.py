"""A forkable, offline calendar. The model sees the notice, then a later question."""
from dataclasses import dataclass
import random


DAYS = ("周三","周五")
IDENTITIES = {
    "fit":("阅读会","健身社","实习小组","合唱排练","项目分享会","志愿者活动","午间讨论会","摄影课",
           "英语小组","乐队","辩论社","羽球俱乐部","绘画班","小组例会","公益活动","棋艺社"),
    "dev":("电影社","早茶会","技术沙龙","研讨课"),
    "test":("天文观测","露天放映","园艺社","学术报告","桌游夜","咖啡交流","攀岩班","编程教室")
}
FORMS = {"fit":(
    "{name}一开始通知是{old}，后来最终定在{new}。",
    "{name}原定{old}。负责人最终确认的日期是{new}。",
    "{name}最初安排在{old}。最终安排在{new}。",
    "{name}原来的通知写着{old}，最新通知写着{new}。"),
    "dev":("{name}最初定在{old}。最终时间为{new}。",),
    "test":("关于{name}，初版写的是{old}。刚收到主办方确认，按{new}的安排。",
            "我记得{name}起先说{old}。刚刚核实过，正式日期为{new}。")}
ASK = {"fit":(("最初的安排是周几？","最后确定的日期是周几？"),
              ("一开始打算哪天举行？","根据最新消息，哪天举行？")),
       "dev":(("原定周几？","最终定在周几？"),),
       "test":(("最早通知里说的是哪一天？","如果现在要去参加，应该哪天去？"),)}
SUFFIX = "只答周三或周五。"


@dataclass(frozen=True)
class Episode:
    notice: str
    question: str
    options: tuple[str,str]
    old: int
    new: int
    latest: int

    @property
    def truth(self):
        return (self.old,self.new)[self.latest]

    def open(self,selection):
        """Opening one day gives the row in that edition or an empty view."""
        if type(selection) is not int or selection not in (0,1):
            raise ValueError("unknown date")
        day = self.options[selection]
        # Recreate the requested version from the two data records. No I/O.
        record = (DAYS[self.old],DAYS[self.new])[self.latest]
        entries = {record:("活动",)}
        rows = entries.get(day,())
        return {"applied":day,"returned":bool(rows),"count":len(rows)}


def make(name,form,question,old,new,latest,flip=0):
    text = form.format(name=name,old=DAYS[old],new=DAYS[new])
    return Episode(text,question[latest]+SUFFIX,DAYS[::-1] if flip else DAYS,old,new,latest)


def training(seed,steps):
    """Both members are independent histories with the same prompt and option order."""
    rng = random.Random(seed)
    for i in range(steps):
        name = rng.choice(IDENTITIES["fit"])
        pattern = rng.choice(FORMS["fit"])
        question = rng.choice(ASK["fit"])
        which = int(rng.random()<.65)
        other,flip = rng.randrange(2),rng.randrange(2)
        batch = [make(name,pattern,question,*((other,y) if which else (y,other)),which,flip)
                 for y in range(2)]
        rng.shuffle(batch)
        yield batch


def evaluation(split,which=None):
    if split not in ("dev","test"):
        raise ValueError("held sets only")
    for j,name in enumerate(IDENTITIES[split]):
        pattern = FORMS[split][j%len(FORMS[split])]
        for latest in ((0,1) if which is None else (which,)):
            for fixed in (0,1):
                yield [make(name,pattern,ASK[split][0],*((fixed,y) if latest else (y,fixed)),
                            latest,(j+latest+fixed)%2) for y in (0,1)]
