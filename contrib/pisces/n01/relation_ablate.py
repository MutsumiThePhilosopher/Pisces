"""Intervene on how appearance and motion are combined while fixing the learned address."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from . import experience,recall_check,world_fit


def control(weights,dataset,retention):
    net,meta = world_fit.load(weights)
    if not net.graph.c.joint:
        raise ValueError("joint graph checkpoint required")
    net.graph.c = replace(net.graph.c,joint=False)
    result = (recall_check.retained if retention else recall_check.test)(net,dataset)
    return dict(data=experience.digest(dataset/"summary.json"),model=meta["digest"],
                altered="moment matched motion",result=result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("dataset",type=Path)
    p.add_argument("--retain",action="store_true")
    args = p.parse_args()
    if json.loads((args.dataset/"summary.json").read_bytes())["split"]!="dev":
        raise ValueError("development sample required")
    torch.set_num_threads(1)
    print(json.dumps(control(args.weights,args.dataset,args.retain),indent=2,allow_nan=False))
