"""Train the one-bit binding with no exam questions or test recordings."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from . import hearing,hearing_cell,hearing_corpus
from .backbone import resources
from .hearing import digest
from .hearing_cell import Binding,objective,restore


def run(args):
    start = time.monotonic()
    if args.output.exists() or not 1<=args.steps<=1500:
        raise ValueError("bounded new training required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with safe_open(args.material,framework="pt") as saved:
        recipe = json.loads(saved.metadata()["exercise"])
    if (recipe["source"]!=digest(hearing_corpus.__file__) or recipe["encoder"]!=digest(hearing.__file__)
            or recipe["excluded"]!=len(hearing_corpus.EXCLUDE)):
        raise ValueError("incorrect exercises")
    samples = load_file(args.material)
    x,counts = samples["x"],samples["sections"]
    sections = torch.arange(len(counts)).repeat_interleave(counts)
    if len(x)!=len(sections) or len(counts)<8 or (counts<4).any():
        raise ValueError("must include independent books")
    net = Binding()
    net.calibrate(x)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015)
    groups = [s for s in torch.arange(len(x)).split(counts.tolist())]
    records = []
    for i in range(1,args.steps+1):
        chosen = torch.randperm(len(groups))[:6].tolist()
        # Sample without replacement. Never turn a duplicate into a negative.
        ids = torch.cat([groups[j][torch.randperm(len(groups[j]))[:18]] for j in chosen])
        loss = objective(net,x[ids],sections[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i%150==0 or i==args.steps or i==1:
            records.append([i,float(loss.detach())])
            print(i,round(float(loss.detach()),4),file=sys.stderr,flush=True)
    options = dict(material=digest(args.material),program=digest(__file__),cell=digest(hearing_cell.__file__),
                   seed=args.seed,steps=args.steps,features=digest(hearing.__file__),
                   weights=recipe["weights"],n=len(x),count=sum(v.numel() for v in net.parameters()))
    save_file(net.state_dict(),args.output,metadata={"protocol":json.dumps(options)})
    deployed = restore(args.output,options["weights"])
    torch.testing.assert_close(net.representation(x[:16,0]),deployed.representation(x[:16,0]),rtol=0,atol=0)
    return dict(setup=options,records=records,output=digest(args.output),
                seconds=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("material",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",default=71931,type=int)
    cli.add_argument("--steps",default=600,type=int)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
