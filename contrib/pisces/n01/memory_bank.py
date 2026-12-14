"""Offline readout study. Fix one trained semantic writer and save ONLY its impressions."""
import argparse
import json
from pathlib import Path
import random
import time

import torch
from safetensors.torch import save_file

from .backbone import file_id,resources
from .closed import mount,write_inputs
from .schedule import IDENTITIES,FORMS,DAYS


def notices(split):
    if split=="fit":
        return [[form.format(name=name,old=a,new=b) for a in DAYS for b in DAYS]
                for name in IDENTITIES[split] for form in FORMS[split]]
    return list(write_inputs(split))


def shuffle(n):
    indices = list(range(n))
    random.Random(92477+n).shuffle(indices)
    return indices


@torch.inference_mode()
def encode(args):
    pipe,bridge,meta = mount(args.model,args.adapter,args.threads)
    t0 = time.perf_counter()
    buf = []
    content = notices(args.split)
    for group in content:
        if len(set(group))!=4:
            raise ValueError("missing factual branch")
        s = pipe.write(bridge,bridge.initial(len(group)),group).submitted
        buf.append(s.clone())
    states = torch.cat(buf)
    if not torch.isfinite(states).all():
        raise ValueError("non-finite write")
    if args.output.exists():
        raise FileExistsError("retain prior evidence")
    save_file({"state":states[shuffle(len(states))].contiguous()},str(args.output))
    return dict(regime="frozen writer, no future queries in the state",
                version=meta,seconds=time.perf_counter()-t0,bytes_per_history=bridge.c.state_bytes,
                n=len(states),split=args.split,sha256=file_id(args.output),program=file_id(__file__),
                resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("adapter")
    cli.add_argument("output",type=Path)
    cli.add_argument("--split",choices=("fit","dev","test"),required=True)
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(encode(cli.parse_args()),indent=2,allow_nan=False))
