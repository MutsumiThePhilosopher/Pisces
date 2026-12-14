"""Pick a surprising discrepancy without access to the actual search mode.

An immutable paper slip describes a failed prediction and two of the
actor's own hypotheses. The separate reader can propose plain test data.
Only the examiner has the real implementation identity and future tasks.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from random import Random
import time

import torch

from .backbone import file_id,resources
from .discovery import Experience
from .discovery_actor import impressions,recollect
from .discovery_fit import restore
from .discovery_room import window
from .discovery_study import begin
from .discovery_tools import Probe


# Public names of previously encountered interfaces, never the test setting.
PUBLIC = (
    ("fnmatch.fnmatchcase(path, pattern)", "fnmatch.fnmatchcase"),
    ("Path(root).glob(pattern)", "pathlib.Path.glob"),
    ("glob.glob(pattern, root_dir=root, recursive=True)", "glob.glob"),
    ("PureWindowsPath(path).match(pattern)", "pathlib.PurePath.match"),
    ("Path(root).glob(pattern, case_sensitive=False)", "pathlib.Path.glob"),
    ("PurePosixPath(path).match(pattern)", "pathlib.PurePath.match"),
)


@dataclass(frozen=True)
class Question:
    target: str
    expression: str
    prediction: float
    found: bool
    hypotheses: tuple
    public: tuple
    rank: float


def choose(menu, experience, forecast):
    if len(menu.recent)<1:
        return None
    p = forecast.mass
    actual = experience.received[1][-1]
    initial = float(experience.recent[-1] @ p)
    if -math.log2(initial if actual else 1.-initial)<1.5:
        return None
    forecast.observe(Experience(102,experience.recent[-1],actual))
    q = forecast.mass
    if q[-1]>=q[:-1].max():
        return None
    # No setting names enter the choice of topic. Ask only when two
    # plausible hypotheses could disagree on other examples.
    first,second = torch.topk(q[:-1],2).indices.tolist()
    if q[second]<.035:
        return None
    spread = (experience.options[:,first]-experience.options[:,second]).abs().max()
    if spread<.4:
        return None
    current = menu.recent[-1]
    rank = float(spread*q[second])*(-math.log2(initial if actual else 1.-initial))
    return Question(current.target,current.expression,initial,actual,(first,second),
                    (PUBLIC[first],PUBLIC[second]),rank)


def face(seed,split):
    dynamics = Random(seed+51131)
    role = "changed" if dynamics.random()<.5 else "steady"
    return window(split,Random(seed),role)


def encounter(seed,split,predict):
    item = face(seed,split)
    inputs,calls = begin([item],predict)
    x = inputs[0]
    # Blind spot detected from the forecast made before the last receipt.
    from .discovery_actor import Options
    incomplete = Options(x.prior,x.recent[:-1],x.options,(x.received[0],x.received[1][:-1]))
    memory = recollect([incomplete],.18)[0]
    question = choose(item.visible,x,memory)
    return question,inputs,calls


def select(args,predict):
    ranked = []
    calls = 0
    for j in range(args.pool):
        gap,_,spent = encounter(args.seed+j,args.split,predict)
        calls += spent
        if gap is not None:
            ranked.append((gap.rank,j,gap))
    picks,seen = [],set()
    for _,i,gap in sorted(ranked,reverse=True):
        key = tuple(sorted(gap.hypotheses))
        if key not in seen:
            seen.add(key)
            picks.append((i,gap))
        if len(picks)==args.count:
            break
    return picks,len(ranked),calls


def parse(raw,question):
    """No code evaluation. Only bounded plain data for the offline folder."""
    if type(raw) is not str or len(raw)>260:
        return None
    try:
        fields = json.loads(raw.strip())
        if (not isinstance(fields,list) or len(fields)!=4 or
                any(type(x) is not int or x not in (0,1) for x in fields[2:]) or
                any(type(t) is not str or len(t)>64 for t in fields[:2])):
            return None
        probe = Probe(*fields[:2])
    except (ValueError,RecursionError):
        return None
    if probe.target==question.target and probe.expression==question.expression:
        return None
    return probe,tuple(bool(k) for k in fields[2:])


def released(gap):
    info = asdict(gap)
    del info["hypotheses"]
    return info


def run(args):
    if not 1<=args.count<=15 or not args.count<=args.pool<=2048 or args.output.exists():
        raise ValueError("bounded trial size and new output required")
    start = time.monotonic()
    torch.set_num_threads(1)
    net,vocab,proto = restore(args.model)
    predict = lambda text: impressions(net,vocab,proto["scale"],text)
    picks,ready,calls = select(args,predict)
    if not picks:
        raise ValueError("no new discrepancy selected")
    with args.output.open("x") as f:
        json.dump([released(q) for i,q in picks], f, ensure_ascii=False, indent=2,allow_nan=False)
    return dict(weights=file_id(args.model),source=file_id(__file__),questions=file_id(args.output),
                pool=args.pool,calls=calls,eligible=ready,selected=[j for j,q in picks],
                split=args.split,seed=args.seed,elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",type=int,default=971914)
    cli.add_argument("--pool",type=int,default=192)
    cli.add_argument("--count",type=int,default=4)
    cli.add_argument("--split",choices=("dev","test"),default="dev")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
