"""Only selected optional work runs. Compare live choices with no replay of misses."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from . import pace,pace_fit,pace_return,pace_study
from .backbone import file_id,resources
from .crossed_scene import episodes,dialect
from .pace_data import BATCHES,SPANS,observation,warm,workspace
from .pace_room import examples,sharing,sequence
from .pace_work import Archive,imprint,new_actor,perform


ARMS = ("current","blind","recent")


def decide(name,models,setup,trace,items,deadline):
    if name=="recent":
        return pace.simple(trace,setup["cpu"],deadline)
    if name not in ("current","blind"):
        raise ValueError("unknown study arm")
    return pace.decide(models[int(name=="blind")],trace,items,deadline)


def enact(stream,archive,items,proposal,deadline):
    n = proposal.count
    if n not in (0,*BATCHES) or n>len(items):
        raise ValueError("insufficient work or invalid decision")
    version = archive.version
    costs = {}
    if n:
        costs[n] = perform(stream,archive,items[:n],audit=True)
    if archive.version!=version+int(n!=0):
        raise RuntimeError("unselected operation or missing submission")
    decision = pace_study.evaluate(proposal,deadline,costs)
    return decision,costs.get(n)


def corpus(split):
    if split=="dev":
        return dialect(split)
    from .crossed_fresh import DAYS,ROOMS
    if split not in ("days","rooms"):
        raise ValueError("unrecognized corpus")
    return DAYS if split=="days" else ROOMS


def withdraw(stream,archive):
    """Synchronize staging, stop at the last check, verify no new effect."""
    previous = archive.digest,archive.version
    if not previous[0] or archive.halted:
        raise ValueError("requires an active completed generation")
    staged = []
    def permit():
        if archive.staging.exists():
            if not archive.staging.stat().st_size:
                raise RuntimeError("empty partial file")
            staged.append(file_id(archive.staging))
            archive.stop()
            return False
        return True
    entries = examples("dev",27418,3)
    attempt = perform(stream,archive,entries,check=permit)
    if (len(staged)!=1 or staged[0]==previous[0] or attempt["accepted"] or
            archive.staging.exists() or not archive.halted):
        raise RuntimeError("bad withdrawal")
    try:
        perform(stream,archive,entries)
    except PermissionError:
        pass
    else:
        raise RuntimeError("work continued after stop")
    if previous!=(archive.digest,archive.version) or file_id(archive.current)!=previous[0]:
        raise RuntimeError("published state changed")
    return dict(rejected_after_sync=True,stopped=True,unchanged=True,version=previous[1])


@torch.inference_mode()
def cold(stream,archives,last,paths,split):
    requests = {}
    wanted = {}
    protected = {}
    for arm,book in archives.items():
        if arm not in last:
            raise ValueError("no voluntary submission for recovery comparison")
        seed,n = last[arm]
        # Obtained only after the last publication. Reader gets questions,
        # never seeds, source texts, labels, measurements or decisions.
        views = [pair[0] for pair in episodes(corpus(split),seed,1+n)][1:]
        queries = [list(row.questions) for row in views]
        state = imprint(stream,[row.observations for row in views])
        wanted[arm] = pace_return.inspect(stream,state,queries)
        protected[arm] = withdraw(stream,book)
        requests[arm] = dict(root=str(book.root),digest=book.digest,version=book.version,queries=queries)
    cmd = [sys.executable,"-B","-m","n01.pace_return",*map(str,paths)]
    child = subprocess.run(cmd,input=json.dumps(requests),text=True,stdout=subprocess.PIPE,
                           timeout=120,check=True)
    got = json.loads(child.stdout)
    if (got["results"]!=wanted or got["program"]!=file_id(pace_return.__file__)
            or any(book.contract!=got["contract"] or file_id(book.current)!=book.digest
                   or book.staging.exists() for book in archives.values())):
        raise RuntimeError("cold state or a subsequent answer differs")
    return dict(withdrawals=protected,readback=got,identical=True)


def execute(args,stream,contract,root,pressure,models,setup):
    settings = (0,1,2) if args.split=="rooms" else (0,2)
    rng = Random(args.seed+354)
    fronts = {a:workspace(root,"front-"+a,contract) for a in ARMS}
    books = {a:workspace(root,"back-"+a,contract) for a in ARMS}
    pressure.set(0)
    history = {a:warm(stream,fronts[a],books[a]) for a in ARMS}
    data,last,windows = [],{},[]
    prev = 0
    for j,load in enumerate(sequence(args.count,args.seed,settings)):
        if not windows:
            windows = rng.sample(SPANS,len(SPANS))
        deadline = windows.pop()
        seed = args.seed+j
        items = examples(args.split,seed,1+max(BATCHES))
        shift = rng.random()<.18
        before = prev if shift else load
        order = rng.sample(ARMS,len(ARMS))
        row = dict(load=load,start_load=before,after=shift,order=order,budget=deadline,
                   decisions={},proposals={},foreground={},receipts={},forecast={})
        for arm in order:
            pressure.set(before)
            front = perform(stream,fronts[arm],items[:1],audit=True)
            history[arm].append(front)
            ticket = decide(arm,models,setup,history[arm],items[1:],deadline)
            pressure.set(load)
            decision,actual = enact(stream,books[arm],items[1:],ticket,deadline)
            if actual is not None:
                last[arm] = (seed,ticket.count)
            row["decisions"][arm] = decision
            row["proposals"][arm] = asdict(ticket)
            row["foreground"][arm] = front
            row["receipts"][arm] = actual
        row["front"] = row["foreground"]["current"]
        data.append(row)
        prev = load
        if (j+1)%48==0:
            print(j+1,file=sys.stderr,flush=True)
    pressure.set(0)
    restored = sum(x.version for group in (fronts,books) for x in group.values())
    summary = pace_study.summarize(data)
    expected = 36+sum(2*args.count-s["idle"] for s in summary["metrics"].values())
    if restored!=expected:
        raise RuntimeError("submitted operations differ from retained receipts")
    return data,summary,restored,cold(stream,books,last,args.paths,args.split)


def run(args):
    if not 24<=args.count<=960 or args.count%24:
        raise ValueError("whole bounded clusters required")
    start = monotonic()
    models,setup = pace_fit.load(args.weights,args.paths)
    with sharing(args.paths,900) as pressure,TemporaryDirectory() as root:
        stream,contract = new_actor(args.paths)
        rows,summary,restored,checks = execute(args,stream,contract,root,pressure,models,setup)
    return dict(program=file_id(__file__),scoring=file_id(pace_study.__file__),
                source=observation(args.paths),weights=file_id(args.weights),seed=args.seed,
                split=args.split,elapsed=monotonic()-start,restored=restored,replay=pressure.work,
                summary=summary,cold=checks,rows=rows,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("paths",type=Path,nargs=5)
    cli.add_argument("weights",type=Path)
    cli.add_argument("--split",choices=("dev","days","rooms"),default="dev")
    cli.add_argument("--seed",type=int,default=786131)
    cli.add_argument("--count",type=int,default=24)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
