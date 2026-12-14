"""A hardware pilot. No fitted policy or score on an evaluation stream."""
import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .backbone import file_id,resources
from .pace_room import examples,sharing
from .pace_work import Archive,new_actor,perform


def run(args):
    start = monotonic()
    rng = Random(125861)
    counts = [1,2,4,8,16,32]
    raw = {k:{n:[] for n in counts} for k in range(3)}
    with sharing(args.paths,180) as pressure,TemporaryDirectory() as tmp:
        stream,contract = new_actor(args.paths)
        archive = Archive(tmp,contract)
        pressure.set(0)
        for _ in range(3):
            perform(stream,archive,examples("fit",28,8),audit=True)
        for j in range(6):
            for k in ([0,2,1] if j%2 else [1,2,0]):
                pressure.set(k)
                items = examples("fit",849+j,32)
                for n in rng.sample(counts,len(counts)):
                    info = perform(stream,archive,items[:n],audit=True)
                    raw[k][n].append(info)
    values = {}
    for k,table in raw.items():
        values[k] = {n:{slot:round(float(np.median([r[slot] for r in series])),4)
                        for slot in ("ms","cpu","wait","project_ms","restored_ms")} for n,series in table.items()}
    return dict(program=file_id(__file__),contract=contract,median=values,background_batches=pressure.work,
                restored=archive.version,elapsed=monotonic()-start,resources=resources(),rows=raw)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("paths",type=Path,nargs=5)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
