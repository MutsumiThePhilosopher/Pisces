"""Sealed material for independent speaker swaps. Never used by the actor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from . import crossed_hold,crossed_scene


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def prepare(mode,seed,count):
    if not 1<=count<=2048:
        raise ValueError("bounded paired material")
    pairs = crossed_scene.episodes(crossed_hold.wording(mode),seed,count)
    rows = [row for pair in pairs for row in pair]
    forward = list(range(len(rows)))
    Random(seed+4732).shuffle(forward)
    inverse = sorted(forward,key=lambda j:forward[j])
    visible = [rows[j].disclose() for j in forward]
    data = {k:json.dumps(xs,ensure_ascii=False,separators=(",",":")).encode()
            for k,xs in zip(("messages","questions"),zip(*visible),strict=True)}
    manifest = dict(mode=mode,seed=seed,count=count,program=digest(__file__),
                    source=digest(crossed_hold.__file__),world=digest(crossed_scene.__file__),
                    files={k:sha256(x).hexdigest() for k,x in data.items()})
    return rows,inverse,data,manifest


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("target",type=Path)
    cli.add_argument("mode",choices=["dev","dates","places"])
    cli.add_argument("seed",type=int)
    cli.add_argument("count",type=int)
    args = cli.parse_args()
    _,_,files,stamp = prepare(args.mode,args.seed,args.count)
    args.target.mkdir(mode=0o700)
    for name,body in files.items():
        (args.target/(name+".json")).write_bytes(body)
    (args.target/"seal.json").write_text(json.dumps(stamp,indent=2))
    print(json.dumps(stamp,indent=2))
