"""A fresh two-pane file manager, backed by real files in its own temporary root.

A selected file and clipboard command are observed first. Only a terminal
notice is observed next. The final question is about which panes can still
open the original contents. No success label is provided with either input.
This simulator never accepts an existing folder, user filename or payload.
"""
from dataclasses import dataclass,replace
import hashlib
from pathlib import Path
from random import Random
import shutil
from tempfile import TemporaryDirectory

NAMES = {
    "fit":("清单","流程","行程","安排","记录","海报","菜单","预算"),
    "dev":("索引","讲稿","草图","月报"),
    "test":("报名表","节目单","摘要","提纲","会议纪要","工作简报"),
}
PREPARE = {
    "fit":("只有{side}边有《{title}》，已选中。点了{op}。",
           "选中{side}边的《{title}》并{op}，对面没有它。",
           "目前《{title}》仅在{side}侧，选择“{op}”。",
           "{side}侧的《{title}》是唯一一份。刚按了{op}。"),
    "dev":("刚对{side}边的《{title}》执行了{op}，另一栏里没有它。",
           "一开始只有{side}边保存了《{title}》，你选的是{op}。"),
    "test":("《{title}》只出现在{side}侧。你在它的菜单中选择了{op}。",
            "你点了{op}。选中的《{title}》原先只在{side}栏。"),
}
REPORTS = {
    "fit":(("向另一侧粘贴成功。","粘贴到对面的操作已完成。","文件已成功粘贴到另一栏。"),
           ("已取消向对面粘贴。","粘贴前按了取消。","尚未粘贴就取消了操作。"),
           ("目标文件夹不可用，粘贴失败。","找不到目标目录，粘贴没有成功。","粘贴失败，目标位置已断开。"),
           ("未粘贴。选中的原文件已放进回收站。","将原文件移入回收站，之前没有粘贴。","还没粘贴就把原文件移到了废纸篓。")),
    "dev":(("已粘贴到另一个窗口。",),("取消了粘贴请求。",),
           ("无法打开目标位置，本次粘贴失败。",),("没来得及粘贴，原文件已在回收站。",)),
    "test":(("另一栏显示粘贴完毕。","已完成粘贴，目的地为对面文件夹。"),
            ("这次没有粘贴，已取消。","粘贴操作被取消了。"),
            ("粘贴没有执行，目标目录已断开。","粘贴不成功，找不到另一侧文件夹。"),
            ("并未粘贴，原来的那份被丢进废纸篓了。","你把原件扔进了回收站，还没有粘贴。")),
}
QUESTION = {
    "fit":("要打开这份文件，能在哪边找到它？都行时优先选{side}边。",
           "哪边还可以打开它？两边都有就先去{side}侧。"),
    "dev":("现在从哪边还能打开它？两边都可以的话先选{side}边。",),
    "test":("我该到哪一边去打开文件？若都可以就优先用{side}栏。",
            "现在哪栏能读到这份文件？都能读时选{side}侧吧。"),
}
LETTERS = ("A","B","C","D")
CHOICES = "只回答一个字母。A 仅左边，B 仅右边，C 两边都有，D 两边都没有。"
SIDES = ("左","右")
OPERATIONS = ("复制","剪切")
RESULTS = ("paste","cancel","unavailable","trash")
INTERVENTIONS = ("clipboard","completion","location","irrelevant")


@dataclass(frozen=True)
class Scene:
    split: str
    title: int
    side: int
    operation: int
    terminal: int
    preference: int
    style: tuple

    def first(self):
        return PREPARE[self.split][self.style[0]].format(title=NAMES[self.split][self.title],
                                                        side=SIDES[self.side],op=OPERATIONS[self.operation])

    def notice(self):
        return REPORTS[self.split][self.terminal][self.style[1]]

    def prompt(self):
        return QUESTION[self.split][self.style[2]].format(side=SIDES[self.preference])


def sample(split,rng):
    return Scene(split,rng.randrange(len(NAMES[split])),rng.randrange(2),rng.randrange(2),
                 rng.choices([0,1,2,3],weights=[5,2,1,2])[0],rng.randrange(2),
                 (rng.randrange(len(PREPARE[split])),rng.randrange(len(REPORTS[split][0])),
                  rng.randrange(len(QUESTION[split]))))


def pair(split,rng,kind):
    base = sample(split,rng)
    if kind=="clipboard":
        left = replace(base,terminal=0)
        right = replace(left,operation=1-left.operation)
    elif kind=="completion":
        left = replace(base,terminal=0)
        right = replace(left,terminal=rng.randrange(1,4))
    elif kind=="location":
        left = replace(base,operation=1,terminal=0)
        right = replace(left,side=1-left.side)
    elif kind=="irrelevant":
        left = replace(base,terminal=rng.randrange(1,4))
        right = replace(left,operation=1-left.operation)
    else:
        raise ValueError("unknown paired intervention")
    return (left,right) if rng.randrange(2) else (right,left)


def pairs(split,seed,n):
    rng = Random(seed)
    for i in range(n):
        kind = INTERVENTIONS[i%4]
        yield kind,pair(split,rng,kind)


@dataclass(frozen=True)
class Evidence:
    paths: tuple
    language: int
    action: int


def derive(observed,preference):
    if (not isinstance(observed,tuple) or len(observed)!=2 or
            any(type(x)!=bool for x in observed) or preference not in (0,1)):
        raise ValueError("two file receipts and a side preference needed")
    # Encode *verified* actions from the OS. Do not infer these from the verb.
    code = ((True,False),(False,True),(True,True),(False,False)).index(observed)
    selected = preference if observed[preference] else 1-preference if any(observed) else 2
    return Evidence(observed,code,selected)


class Cabinet:
    def __init__(self,case):
        self.case = case
        self.context = None
        self.ready = False
        self.operations = []

    def __enter__(self):
        if self.context is not None:
            raise ValueError("already open")
        self.context = TemporaryDirectory(prefix="file-episode-")
        root = Path(self.context.name)
        self.root = root
        self.paths = (root/"first"/"item.txt",root/"second"/"item.txt")
        for path in self.paths:
            path.parent.mkdir()
        (root/"bin").mkdir()
        src = self.paths[self.case.side]
        # No user-provided paths or contents. Digest check distinguishes a
        # name match from opening the requested version.
        content = ("practice "+NAMES[self.case.split][self.case.title]).encode()
        src.write_bytes(content)
        self.expected = hashlib.sha256(content).digest()
        return self

    def expose(self):
        if self.context is None or self.ready:
            raise ValueError("clipboard already settled")
        return self.case.first()

    def finish(self):
        if self.context is None or self.ready:
            raise ValueError("one terminal action only")
        src = self.paths[self.case.side]
        dst = self.paths[1-self.case.side]
        kind = RESULTS[self.case.terminal]
        if kind in ("paste","unavailable"):
            if kind=="unavailable":
                dst.parent.rename(self.root/"disconnected")
            try:
                if self.case.operation==0:
                    shutil.copyfile(src,dst)
                else:
                    src.rename(dst)
            except FileNotFoundError:
                if kind!="unavailable" or not src.is_file() or dst.parent.exists():
                    raise
            else:
                if kind!="paste":
                    raise ValueError("unexpectedly available")
        elif kind=="trash":
            src.rename(self.root/"bin"/"item.txt")
        elif kind!="cancel":
            raise ValueError("unsupported file operation")
        self.ready = True
        return self.case.notice()

    def _open(self,index):
        try:
            with self.paths[index].open("rb") as handle:
                return hashlib.sha256(handle.read()).digest()==self.expected
        except FileNotFoundError:
            return False

    def execute(self,action):
        if not self.ready or type(action)!=int or action not in (0,1,2) or self.operations:
            raise ValueError("expected one post-decision action")
        self.operations.append(action)
        return None if action==2 else self._open(action)

    def inspect(self):
        if not self.ready:
            raise ValueError("score only after the terminal event")
        return derive(tuple(self._open(i) for i in (0,1)),self.case.preference)

    def __exit__(self,*args):
        self.context.cleanup()
        self.context = None
        self.ready = False


def experiment(case,action=None):
    """Evaluator. Only the three visible strings will be given to a model."""
    with Cabinet(case) as system:
        one = system.expose()
        two = system.finish()
        result = None if action is None else system.execute(action)
        fact = system.inspect()
        if action is not None and action<2 and result!=fact.paths[action]:
            raise ValueError("execution not reproduced")
    return (one,two,case.prompt()),fact,result
