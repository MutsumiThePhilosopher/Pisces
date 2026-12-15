"""Additional real practice in the same two training toolkits, under changed visitation orders."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import time

import numpy as np

from surface_tabs import OUT,contact,guard,locations,opened,sample


def exercise(d,kind,seed):
    rng = Random(seed+31277)
    n = rng.choice([4,5,6])
    points = locations(kind)[:n]
    if n==6:
        (x,y),(xx,_) = points[-2:]
        points.append((xx+xx-x,y))
    queue = rng.sample(range(n),n)
    if queue[0]==0:
        queue[0],queue[1] = queue[1],queue[0]
    with opened(d,kind,seed,n):
        pictures,requested,times = [d.see()],[],[]
        active = None
        def run(a,b=None,external=False):
            nonlocal active
            start = time.monotonic()
            if active==a:
                d.position(1,1)
                d.sync(d.display,0)
                time.sleep(.54)
            operation = contact(points[a],None if b is None else points[b])
            image,_ = sample(d,operation,.14)
            pictures.append(image)
            times.append(time.monotonic()-start)
            requested.append((0,)*7 if external else operation)
            active = b if b is not None else a
        for i in queue:
            run(i)
        # A mixture of ordinary selection and rearrangements, some not enacted by the agent.
        a,b = rng.sample(range(n),2)
        kind_of_change = rng.randrange(4)
        if kind_of_change:
            run(a,b,external=kind_of_change>1)
        else:
            run(a)
        while len(times)<12:
            for i in rng.sample(range(n),n):
                if len(times)==12:
                    break
                run(i)
        return dict(rgb=np.stack(pictures),motor=np.asarray(requested,dtype="<f4"),dt=np.asarray(times,dtype="<f4"))


def main(split,seed,groups):
    from surface_x import Display
    if split not in ("train","dev") or not 1<=groups<=48:
        raise ValueError("bad sample")
    d = Display()
    rows = []
    start = time.monotonic()
    for k in range(groups):
        records = [exercise(d,("notebook","pages")[(k+i)%2],seed+743*(k*6+i)) for i in range(6)]
        data = {key:np.stack([r[key] for r in records]) for key in records[0]}
        name = OUT/f"series{k:03d}.npz"
        with name.open("xb") as f:
            np.savez_compressed(f,**data)
        change = np.abs(np.diff(data["rgb"].astype("i2"),axis=1)).mean(axis=(2,3,4))
        rows.append(dict(file=name.name,digest=sha256(name.read_bytes()).hexdigest(),
                         changed=int((change>.5).sum())))
        print(k,rows[-1]["changed"],round(time.monotonic()-start,2),flush=True)
    sources = {p.name:sha256(p.read_bytes()).hexdigest() for p in Path("/experiment").glob("*.py")}
    with (OUT/"summary.json").open("x") as f:
        json.dump(dict(split=split,seed=seed,source=sources,rows=rows),f)


if __name__=="__main__":
    guard()
    if sys.argv[1:]==["options"]:
        import subprocess
        subprocess.run(["thunar","--help"],check=True)
    else:
        main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
