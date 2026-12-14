"""Untrained codepoint features. Measures how far surface overlap alone goes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from . import file_cues,file_scene,file_turn
from .backbone import file_id,resources
from .semantic import fingerprint


class Glyphs:
    def __init__(self,d=1024):
        self.info = dict(kind="unigram",width=d,source=file_id(__file__))

    def __call__(self,lines):
        d = self.info["width"]
        result = torch.zeros(len(lines),1,d)
        for i,line in enumerate(lines):
            for symbol in line:
                h = int.from_bytes(hashlib.blake2b(symbol.encode(),digest_size=8).digest(),"little")
                result[i,0,h%d] += 1. if h>>63 else -1.
        return F.normalize(result,dim=-1)


def cache(path,split):
    torch.set_num_threads(1)
    start = time.perf_counter()
    if path.exists():
        raise FileExistsError("preserve existing features")
    actor = Glyphs()
    groups = file_cues.forms(split)
    lines = sum(groups,())
    x = actor(lines)
    setup = dict(program=file_id(file_cues.__file__),scene=file_id(file_scene.__file__),
                 encoder=actor.info,split=split,material=fingerprint(lines),
                 lengths=list(map(len,groups)),shape=list(x.shape),
                 scope="Only training and development. Signed hash of each Unicode codepoint.")
    save_file({"data":x},str(path),metadata={"configuration":json.dumps(setup)})
    return dict(config=setup,backend=None,elapsed=time.perf_counter()-start,resources=resources(),
                weights=file_id(path))


if __name__=="__main__":
    if sys.argv[1:2]==["prepare"]:
        cli = argparse.ArgumentParser()
        cli.add_argument("output",type=Path)
        cli.add_argument("--split",choices=("fit","dev"),required=True)
        args = cli.parse_args(sys.argv[2:])
        result = cache(args.output,args.split)
    else:
        args = file_turn.parser().parse_args()
        if args.model or args.table or args.tokenizer:
            raise ValueError("untrained control")
        result = file_turn.run(args,Glyphs())
    print(json.dumps(result,indent=2,allow_nan=False))
