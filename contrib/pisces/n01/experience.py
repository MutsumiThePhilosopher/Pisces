"""Offline conversion of the lab record. Raw evidence is the only source of targets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import optics


def digest(path):
    with Path(path).open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_series(path):
    metadata = json.loads((path/"summary.json").read_bytes())
    if metadata["split"] not in ("train","dev"):
        raise ValueError("invalid stream")
    for i,row in enumerate(metadata["rows"]):
        data = path/f"series{i:03d}.npz"
        if row["file"]!=data.name or data.is_symlink() or digest(data)!=row["digest"]:
            raise ValueError("source changed")
        with np.load(data,allow_pickle=False) as z:
            if set(z.files)!={"rgb","motor","dt"}:
                raise ValueError("only raw observations allowed")
            rgb,motor,dt = [torch.from_numpy(z[k]) for k in ("rgb","motor","dt")]
        if (rgb.shape!=(6,13,100,160,3) or motor.shape!=(6,12,7) or dt.shape!=(6,12)
                or not motor.isfinite().all() or not dt.isfinite().all() or dt.min()<=0):
            raise ValueError("unusable record")
        yield rgb,motor,dt


@torch.no_grad()
def transform(rgb,motor,dt):
    b,t = rgb.shape[:2]
    if motor.shape[:2]!=(b,t-1) or dt.shape!=(b,t-1):
        raise ValueError("observations must bracket every motor receipt")
    vision = optics.expose(rgb.flatten(0,1)).unflatten(0,(b,t))
    event,quality = zip(*(optics.compare(rgb[:,i],rgb[:,i+1]) for i in range(t-1)))
    return dict(view=vision,motor=motor,dt=dt,reading=torch.stack(event,1),
                mask=torch.stack(quality,1))


def prepare(source,destination):
    started = time.monotonic()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("keep earlier evidence")
    original = json.loads((source/"summary.json").read_bytes())
    raw = []
    for i,block in enumerate(load_series(source)):
        raw.append(transform(*block))
        print(i+1,round(time.monotonic()-started,3),file=sys.stderr,flush=True)
    batch = {k:torch.cat([s[k] for s in raw]) for k in raw[0]}
    meta = dict(split=original["split"],seed=original["seed"],sensor=digest(optics.__file__),
                source=digest(source/"summary.json"),recorder=original["source"],
                episodes=len(batch["motor"]),steps=batch["motor"].shape[1],
                changed=sum(r["changed"] for r in original["rows"]))
    save_file(batch,str(destination),metadata={"info":json.dumps(meta)})
    return dict(meta,digest=digest(destination),seconds=time.monotonic()-started)


def read(paths,split):
    stores = []
    seen = set()
    records = []
    for path in paths:
        with safe_open(path,framework="pt") as f:
            meta = json.loads(f.metadata()["info"])
            if meta["sensor"]!=digest(optics.__file__) or meta["split"]!=split or meta["source"] in seen:
                raise ValueError("invalid split, sensor or duplicate")
            stores.append({k:f.get_tensor(k) for k in ("view","motor","dt","reading","mask")})
            seen.add(meta["source"])
            records.append(dict(meta,digest=digest(path)))
    return {k:torch.cat([x[k] for x in stores]) for k in stores[0]},records


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.source,args.destination),indent=2))
