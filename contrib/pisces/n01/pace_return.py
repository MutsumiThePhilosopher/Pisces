"""A new process re-opens only the published impressions and answers late queries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch

from .backbone import file_id
from .crossed_turn import read
from .pace_work import Archive,new_actor


def checksum(value):
    if not torch.isfinite(value).all():
        raise ValueError("invalid state")
    z = value.detach().cpu().contiguous()
    h = sha256(str((z.dtype,tuple(z.shape))).encode())
    h.update(z.numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def inspect(stream,state,queries):
    if not 1<=len(state)<=32 or len(queries)!=len(state):
        raise ValueError("one group of late questions per saved impression")
    answers = read(stream,stream.base.decoder,stream.net.read,state,queries,controls=False)
    return dict(memory=checksum(state),answers={k:checksum(v) for k,v in answers.items()},
                impressions=len(state),questions=len(state)*8)


def run(paths,requests):
    begin = monotonic()
    torch.set_num_threads(1)
    stream,identity = new_actor(paths)
    out = {}
    if not 1<=len(requests)<=3:
        raise ValueError("expected up to three independent snapshots")
    for key,row in requests.items():
        if set(row)!={"root","version","digest","queries"}:
            raise ValueError("unexpected input to reader")
        memory = Archive.resume(row["root"],identity,row["version"],row["digest"])
        out[key] = inspect(stream,memory,row["queries"])
    return dict(results=out,contract=identity,program=file_id(__file__),seconds=monotonic()-begin)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths",nargs=5,type=Path)
    print(json.dumps(run(parser.parse_args().paths,json.load(sys.stdin)),allow_nan=False))
