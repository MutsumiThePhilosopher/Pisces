"""Hidden configuration changes, ordinary open-file tasks and controlled distractors.

The world makes pairwise searches explicit user-visible options, hides
the implementation from inference, and admits observations one at a time.
A coin-flip window is a named negative control, not a claim about real I/O.
"""
from dataclasses import dataclass
from random import Random

from .discovery_tools import EXTENSIONS, EXTRA, MODES, Folder, Probe, exercise, fresh


REGIMES = ("mixed","steady","unseen","random","transfer")
RECENT = 2
OLD = 14
MENU = 10
TASKS = 6
WINDOWS = 4


@dataclass(frozen=True)
class Menu:
    past: tuple
    recent: tuple
    options: tuple


@dataclass(frozen=True)
class Window:
    mode: str
    prior: int
    live: int
    visible: Menu
    future: tuple
    noise: tuple

    def entry(self, stage, slot):
        items = self.future if stage=="future" else getattr(self.visible,stage)
        if type(slot) is not int or not 0<=slot<len(items):
            raise ValueError("invalid action")
        return items[slot]

    def observation(self,app,stage,slot):
        if stage not in ("past","recent","options","future"):
            raise ValueError("unknown phase")
        probe = self.entry(stage,slot)
        choice = self.prior if stage=="past" else self.live
        if choice==-1:
            start = dict(past=0,recent=OLD,options=OLD+RECENT,future=OLD+RECENT+MENU)
            return self.noise[start[stage]+slot]
        return app.contains(probe,choice)


def alternative(probe,rng):
    # Ordinary alternate ways of looking for the same file, including a
    # recursive search, a prefix, searching in subfolders or by extension.
    leaf = probe.target.split("/")[-1]
    ext = leaf.rsplit(".",1)[1]
    variants = ("**/*."+ext.lower(),"*."+ext,"*/"+leaf,"*/*."+ext,"*"+leaf.lstrip(".")[:3]+"*",
                "**/"+leaf,leaf,"*."+ext.upper())
    return Probe(probe.target,rng.choice([v for v in variants if v!=probe.expression]))


def window(split,rng,regime):
    a,b = rng.sample(range(len(MODES)),2)
    if regime=="transfer":
        b = rng.randrange(len(MODES),len(MODES+EXTRA))
    elif regime=="steady":
        b = a
    elif regime=="random":
        a = b = -1
    elif regime=="unseen":
        a = b
    elif regime!="changed":
        raise ValueError("unknown situation")
    # Ordinary practice and free-time options are separated from future
    # targets. Later questions are never passed to the choice function.
    n = OLD+RECENT+MENU
    probes = fresh(split,rng,n)
    names = {p.target for p in probes}
    tasks = []
    while len(tasks)<TASKS*2:
        q = exercise(split,rng,extensions=EXTENSIONS)
        if q.target not in names:
            names.add(q.target)
            tasks.extend((q,alternative(q,rng)))
    noise = tuple(bool(rng.getrandbits(1)) for _ in range(n+len(tasks)))
    known = regime!="unseen"
    visible = Menu(tuple(probes[:OLD]) if known else (),tuple(probes[OLD:OLD+RECENT]) if known else (),
                   tuple(probes[OLD+RECENT:]))
    return Window(regime,a,b,visible,tuple(tasks),noise)


def session(split,seed,regime):
    if regime not in REGIMES:
        raise ValueError("unknown test")
    rng = Random(seed)
    roles = ["changed","steady","random","unseen"] if regime=="mixed" else [regime]*WINDOWS
    rng.shuffle(roles)
    return tuple(window(split,rng,role) for role in roles)


class Table:
    """Isolated counterfactual world. Each press is attached to its own row."""

    def __init__(self,items):
        self.items = items
        self.app = Folder()
        self.asked = set()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.app.__exit__(*args)

    def press(self,channel,slot):
        if type(channel) is not int or not 0<=channel<len(self.items):
            raise ValueError("unavailable workspace")
        if len(self.asked)>=2 or (channel,slot) in self.asked:
            raise PermissionError("probe budget or repeated evidence")
        value = self.items[channel].observation(self.app,"options",slot)
        self.asked.add((channel,slot))
        return value

    def execute(self,choices):
        if len(choices)!=len(self.items):
            raise ValueError("missing forecast")
        receipts = []
        for window,selected in zip(self.items,choices,strict=True):
            if len(selected)!=TASKS or any(type(k) is not int or k not in (0,1,2) for k in selected):
                raise ValueError("an unavailable choice")
            receipts.append([None if action==2 else window.observation(self.app,"future",2*j+action)
                             for j,action in enumerate(selected)])
        return receipts
