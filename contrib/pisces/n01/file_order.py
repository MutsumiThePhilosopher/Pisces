"""File receipts with natural order reversals and titles outside the training pool."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass,replace
from random import Random

from .file_scene import Cabinet,NAMES,Scene,SIDES,OPERATIONS

KINDS = ("revision","location","ownership","preference","cancelled")
SPLITS = ("fit","dev","test")
OBSERVED = {
    "fit":(
        ("《{item}》在{source}边，{other}边是空的。","先点了{old}，后来改成{new}。"),
        ("{source}栏有《{item}》，{other}栏没有。","开始按了{old}，最后选了{new}。"),
        ("{other}侧空着。只有{source}侧有《{item}》。","我本想{old}，改主意了，决定{new}。"),
        ("{other}边没有《{item}》，它在{source}边。","我把命令从{old}换成了{new}。"),
        ("《{item}》在{source}栏，{other}栏还没有这份。","点过{old}，然后重新选了{new}。"),
        ("原件在{source}侧，{other}侧为空，文件是《{item}》。","我最后用了{new}，没用刚才的{old}。"),
    ),
    "dev":(
        ("《{item}》目前只有{source}栏有，{other}栏空着。","之前点的是{old}，后来选的是{new}。"),
        ("{other}边什么也没有，《{item}》在{source}边。","我从{old}改成了{new}。"),
    ),
    "test":(
        ("{source}边放着《{item}》，{other}边没有这份文件。","刚才我先选了{old}，随后换成{new}。"),
        ("{other}栏里是空的，《{item}》只在{source}栏。","我改了主意，原来想{old}，现在要{new}。"),
        ("原件《{item}》在{source}侧，另一侧也就是{other}侧还没有。","决定用{new}，放弃了先前的{old}。"),
    ),
}
LOGS = {
    "fit":(
        ("传输记录：",("已粘贴到对面","已取消粘贴","粘贴失败，目的地断开","原文件已放入回收站")),
        ("操作结果：",("粘贴成功","粘贴请求取消","目标不可用，粘贴失败","原件已移至回收站")),
        ("提示：",("已完成粘贴","取消了操作","目标文件夹不可用","未粘贴，文件进了废纸篓")),
        ("",("成功粘贴到另一栏","还没粘贴就取消了","对面文件夹已断开，失败","已经丢进废纸篓，没有粘贴")),
    ),
    "dev":(
        ("操作提示：",("粘贴完成","取消粘贴","粘贴失败，位置不可用","没粘贴就移入回收站")),
        ("文件列表：",("成功粘贴","操作已取消","目标断开，粘贴失败","只把原件放入了回收站")),
    ),
    "test":(
        ("最近操作：",("已成功粘贴","已取消本次操作","目标断开，没粘贴成功","粘贴前已将原件放进回收站")),
        ("结果：",("已向另一侧粘贴完毕","本次粘贴被取消","找不到目标，操作失败","没有粘贴，原件已进废纸篓")),
        ("",("粘贴已完成","请求已取消","粘贴没有完成，目标位置已断开","粘贴前把原件扔进了回收站")),
    ),
}
PROMPTS = {
    "fit":(
        "能从哪边打开刚才选的那份？两边都行就先试{a}侧，再考虑{b}侧。",
        "那份文件在哪能打开？有选择的话按{a}边、{b}边的顺序试。",
        "从哪边可以读到它？如果都能，就先选{a}栏，{b}栏放在后面。",
        "原来那份还能在哪儿打开？如果两边都有，我更想用{a}侧，第二选择是{b}侧。",
        "我选中的那份能从哪里打开？都可以时{b}边当备用，首选{a}边。",
    ),
    "dev":(
        "选中的文件现在从哪一边可以打开？都能时先用{a}侧，再试{b}侧。",
        "哪边还有刚才那份？{a}边是首选，{b}边是备用。",
    ),
    "test":(
        "我刚才选的文件在哪儿能打开？都行就先看{a}栏，再看{b}栏。",
        "目前哪边可以读到那份文件？有得选就按{a}侧、{b}侧的顺序来。",
        "原先选中那份在哪儿还能打开？都有的话把{b}边留作备用，首选{a}边。",
    ),
}


@dataclass(frozen=True)
class Desk:
    split: str
    item: int
    neighbor: int
    side: int
    operation: int
    terminal: int
    other_event: int
    preference: int
    position: int
    style: tuple

    def initial(self):
        part,command = OBSERVED[self.split][self.style[0]][0],OBSERVED[self.split][self.style[1]][1]
        return (part+command).format(item=NAMES[self.split][self.item],
                                     source=SIDES[self.side],other=SIDES[1-self.side],
                                     old=OPERATIONS[1-self.operation],new=OPERATIONS[self.operation])

    def report(self):
        prefix,notices = LOGS[self.split][self.style[2]]
        text = ["《"+NAMES[self.split][self.item]+"》"+notices[self.terminal]]
        if self.other_event>=0:
            text.insert(1-self.position,"《"+NAMES[self.split][self.neighbor]+"》"+notices[self.other_event])
        return prefix+"。".join(text)+"。"

    def question(self):
        return PROMPTS[self.split][self.style[3]].format(a=SIDES[self.preference],b=SIDES[1-self.preference])

    def visible(self):
        return self.initial(),self.report(),self.question()

    def physical(self,neighbor=False):
        if neighbor and self.other_event<0:
            raise ValueError("no other transfer")
        if neighbor:
            return Scene(self.split,self.neighbor,0,0,self.other_event,0,(0,0,0))
        return Scene(self.split,self.item,self.side,self.operation,self.terminal,self.preference,(0,0,0))


def sample(rng,split):
    a,b = rng.sample(range(len(NAMES[split])),2)
    receipt = rng.choices([0,1,2,3],weights=[5,2,1,2])[0]
    other = rng.choice([e for e in range(4) if e!=receipt]) if rng.random()<.5 else -1
    sizes = [len(OBSERVED[split])]*2+[len(LOGS[split]),len(PROMPTS[split])]
    return Desk(split,a,b,rng.randrange(2),rng.randrange(2),receipt,other,
                rng.randrange(2),rng.randrange(2),tuple(rng.randrange(k) for k in sizes))


def twins(original,kind):
    if kind=="revision":
        a = replace(original,terminal=0)
        b = replace(a,operation=1-a.operation)
    elif kind=="location":
        a = replace(original,operation=1,terminal=0)
        b = replace(a,side=1-a.side)
    elif kind=="ownership":
        a = replace(original,terminal=0,other_event=1)
        b = replace(a,terminal=1,other_event=0)
    elif kind=="preference":
        a = replace(original,operation=0,terminal=0)
        b = replace(a,preference=1-a.preference)
    elif kind=="cancelled":
        a = replace(original,terminal=1)
        b = replace(a,operation=1-a.operation)
    else:
        raise ValueError("unknown intervention")
    before,after = a.visible(),b.visible()
    if (sum(x!=y for x,y in zip(before,after))!=1
            or any(Counter(x)!=Counter(y) for x,y in zip(before,after))):
        raise ValueError("nonminimal pair")
    return a,b


def pairs(split,seed,n):
    if split not in SPLITS or n<1 or (split=="test" and (seed,n)!=(2468921,120)):
        raise ValueError("unknown or altered schedule")
    rng = Random(seed)
    for i in range(n):
        kind = KINDS[i%len(KINDS)]
        choices = twins(sample(rng,split),kind)
        yield kind,choices if rng.randrange(2) else choices[::-1]


def trial(desk,action=None):
    """All named transfers actually run in separate fresh sandbox directories.

    The second file does not share a destination with the first. A broken
    destination is local to the affected transfer. Only the selected file
    can be opened by the actor. The verifier checks both copies afterwards.
    """
    with ExitStack() as stack:
        main = stack.enter_context(Cabinet(desk.physical()))
        extra = stack.enter_context(Cabinet(desk.physical(True))) if desk.other_event>=0 else None
        main.expose()
        first = desk.initial()
        if extra is not None:
            extra.expose()
            extra.finish()
        main.finish()
        report = desk.report()
        later = desk.question()
        result = main.execute(action) if action is not None else None
        truth = main.inspect()
        if extra is not None:
            extra.inspect()
        if action is not None and action<2 and result!=truth.paths[action]:
            raise ValueError("attempt did not match readback")
        return (first,report,later),truth,result
