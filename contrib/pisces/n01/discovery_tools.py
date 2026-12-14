"""Local, disposable search tasks. The scoring environment owns the engine.

The actor only receives plain relative paths, search expressions, and a
receipt from the ONE engine selected by its environment. No shell, host
file listing, user-specified paths, remote I/O, or generated code.
"""
from dataclasses import dataclass
import fnmatch
import glob
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from tempfile import TemporaryDirectory


MODES = ("fnmatchcase", "Path.glob", "glob.glob", "PureWindowsPath.match",
         "Path.glob-insensitive", "PurePosixPath.match")
EXTRA = ("glob.glob-include_hidden", "Windows-fnmatch")
NAMES = {
    "fit": ("agenda","todo","task","archive","contract","flight","meeting","camp","team","notes",
            "timing","work","poster","lecture","menu","track","paper","readme","video","garden","replies",
            "report","copy","project","class","review","photos","release","receipts","local","forms","week",
            "schedule","year","summary","books","timetable","finance","media","projects","drafts","links"),
    "dev": ("outline","memo","design","events","drawing","topics","staff","helper","plan","desk"),
    "test": ("posterboard","reserve","training","abstract","movie","travel","expenses","ticket","calls",
             "supplies","studio","measure","model","fees","checklist","audition","answers","studio2",
             "seminar","journal","clips","download","friends","diary","history","playlist","cards","sites")
}
EXTENSIONS = ("txt","md","pdf","csv","jpg","png","json","docx","log","zip")
FOLDER = {
    "fit": ("files","homework","papers","inbox","public","saves","new","old","documents","local"),
    "dev": ("out","here","temp","latest"),
    "test": ("library","resources","messages","shared","remote","jobs","albums")
}


@dataclass(frozen=True)
class Probe:
    target: str
    expression: str

    def __post_init__(self):
        for s, allowed in ((self.target,r"[a-zA-Z0-9_.-]+"), (self.expression,r"[a-zA-Z0-9_.?*-]+")):
            if type(s) is not str or len(s)>96 or len(s.split("/"))>4:
                raise ValueError("relative name required")
            for part in s.split("/"):
                if (part in (".","..") or not re.fullmatch(allowed,part)
                        or "**" in part and part!="**"):
                    raise ValueError("only bounded relative search probes")
        if self.expression.endswith("/**") or self.expression=="**":
            raise ValueError("file result required")


class Folder:
    """The only files created are empty test files in a fresh directory."""

    def __init__(self):
        self.area = TemporaryDirectory()
        self.path = Path(self.area.name)
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.area.cleanup()

    def contains(self,probe,method):
        if type(probe) is not Probe or type(method) is not int or not 0 <= method < len(MODES+EXTRA):
            raise ValueError("unknown search")
        name,pat = probe.target,probe.expression
        target = self.path / name
        target.parent.mkdir(exist_ok=True,parents=True)
        target.touch(exist_ok=True)
        self.calls += 1
        if method == 0:
            return fnmatch.fnmatchcase(name,pat)
        if method == 1:
            return target in self.path.glob(pat)
        if method == 2:
            return name in glob.iglob(pat,root_dir=self.path,recursive=True)
        if method == 3:
            return PureWindowsPath(name).match(pat)
        if method == 4:
            return target in self.path.glob(pat,case_sensitive=False)
        if method == 5:
            return PurePosixPath(name).match(pat)
        if method == 6:
            return name in glob.iglob(pat,root_dir=self.path,recursive=True,include_hidden=True)
        # Use the standard Windows normalization on both strings.
        from ntpath import normcase
        return fnmatch.fnmatchcase(normcase(name),normcase(pat))


def exercise(split,rng, *, extensions=EXTENSIONS):
    name = rng.choice(NAMES[split])
    ext = rng.choice(extensions)
    folder = rng.choice(FOLDER[split])
    if rng.random()<.14:
        folder = "."+folder
    suffix = rng.choice(("","",str(rng.randrange(1,5)),"-final","-copy","_old"))
    leaf = name+suffix
    show_leaf = rng.choice([leaf,leaf,leaf.capitalize()])
    hidden = "." if rng.random()<.24 else ""
    actual_ext = ext.upper() if rng.random()<.24 else ext
    path = hidden+show_leaf+"."+actual_ext
    level = rng.choices((0,1,2),weights=(4,5,1))[0]
    dirs = ([] if not level else [folder] if level==1 else [folder,rng.choice(FOLDER[split])])
    target = "/".join([*dirs,path])
    # Mixture of everyday searches. None of this determines whether a
    # particular real search operation succeeds.
    start = rng.choice(["*","*","*","*","*","*",name[:2]+"*",name+"*","*"+name+"*",
                        "*",hidden+"*",name[:1]+"?*"])
    end = rng.choice([ext,ext,ext,ext,ext,ext,ext,"*",rng.choice(extensions)])
    prefix = rng.choices(("","**/","*/",folder+"/"),weights=(50,25,15,10))[0]
    return Probe(target,prefix+start+"."+end)


def fresh(split,rng,count,*,seen=(),extensions=EXTENSIONS):
    old = set(seen)
    out = []
    for _ in range(100*count):
        probe = exercise(split,rng,extensions=extensions)
        if probe not in old:
            old.add(probe)
            out.append(probe)
        if len(out)==count:
            return out
    raise ValueError("not enough unique examples")


def histories(split,seed,size):
    """Training and diagnostics only. Cost counts actual calls, including negatives."""
    from random import Random
    probes = fresh(split,Random(seed),size)
    outcomes = []
    for i in range(0,size,32):
        with Folder() as lab:
            for probe in probes[i:i+32]:
                outcomes.append([lab.contains(probe,h) for h in range(len(MODES))])
    return probes,outcomes
