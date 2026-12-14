"""A bounded second workload can share a single processor during measurement.

Only the two temporary workers restrict their own affinity. The inference
code never receives the placement, activity or identity of the other job.
No load is applied to another machine.
"""
from contextlib import contextmanager
import multiprocessing as mp
import os
from random import Random
import sys
from time import monotonic

import torch

from .crossed_scene import episodes,dialect
from .pace_work import imprint,new_actor


def examples(split,seed,n):
    if split in ("fit","dev"):
        catalog = dialect(split)
    elif split in ("days","rooms"):
        from .crossed_fresh import DAYS,ROOMS
        catalog = DAYS if split=="days" else ROOMS
    else:
        raise ValueError("unknown corpus")
    return tuple(pair[0].observations for pair in episodes(catalog,seed,n))


def restrict(core):
    os.sched_setaffinity(0,{core})
    if os.sched_getaffinity(0)!={core}:
        raise RuntimeError("worker placement changed")


@torch.inference_mode()
def neighbour(pipe,paths,core,limit):
    try:
        restrict(core)
        torch.set_num_threads(1)
        stream,_ = new_actor(paths)
        bank = examples("fit",33741,48)
        work = 0
        busy = 0.
        shape = 0
        imprint(stream,bank[:4])
        pipe.send("ready")
        end = monotonic()+limit
        while monotonic()<end:
            wait = .4 if not shape else busy if shape==1 else 0.
            if pipe.poll(wait):
                shape = pipe.recv()
                if shape is None:
                    pipe.send(work)
                    break
                if shape not in (0,1,2):
                    raise ValueError("unrecognized replay setting")
                pipe.send(shape)
            if shape:
                index = 4*(work%12)
                start = monotonic()
                imprint(stream,bank[index:index+4])
                busy = monotonic()-start
                work += 1
    except (BrokenPipeError,EOFError):
        pass
    finally:
        pipe.close()


class Pressure:
    def __init__(self,pipe):
        self.pipe = pipe
        self.current = None
        self.work = None

    def set(self,value):
        if value not in (0,1,2):
            raise ValueError("only measured regimes")
        if self.current!=value:
            self.pipe.send(value)
            if not self.pipe.poll(15) or self.pipe.recv()!=value:
                raise RuntimeError("unavailable work partner")
            self.current = value


@contextmanager
def sharing(paths,seconds):
    if not 30<=seconds<=3600:
        raise ValueError("bound this experiment")
    visible = os.sched_getaffinity(0)
    core = min(visible)
    setup = mp.get_context("spawn")
    control,other = setup.Pipe()
    sibling = setup.Process(target=neighbour,args=(other,paths,core,seconds),daemon=True)
    sibling.start()
    other.close()
    pressure = Pressure(control)
    try:
        restrict(core)
        torch.set_num_threads(1)
        if not control.poll(60) or control.recv()!="ready":
            raise RuntimeError("could not start replay worker")
        yield pressure
        pressure.set(0)
        control.send(None)
        if not control.poll(30):
            raise RuntimeError("failed to finish replay worker")
        pressure.work = control.recv()
        sibling.join(10)
        if sibling.exitcode!=0:
            raise RuntimeError("replay worker failed")
    finally:
        control.close()
        if sibling.is_alive():
            sibling.terminate()
            sibling.join(5)
        if sibling.is_alive():
            sibling.kill()
            sibling.join()
        os.sched_setaffinity(0,visible)


def sequence(count,seed,settings=(0,2),low=4,high=11):
    if not 1<=count<=100000 or not 1<=low<=high<=100:
        raise ValueError("bounded trial")
    rng = Random(seed+6019)
    current = 0
    at = 0
    for j in range(count):
        if j>=at:
            current = rng.choice([v for v in settings if v!=current] or settings)
            at = j+rng.randint(low,high)
        yield current
