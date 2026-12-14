"""Fit a small filter on unlabelled search histories and actual future returns."""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from . import inquiry,inquiry_data
from .backbone import file_id,resources
from .inquiry_data import identity


def restore(path,forecast):
    with safe_open(path,framework="pt") as f:
        cfg = json.loads(f.metadata()["study"])
    if (cfg["source"]!=file_id(inquiry.__file__) or cfg["train"]["version"]!=identity(forecast)
            or cfg["train"]["split"]!="fit" or cfg["train"]["collector"]!=file_id(inquiry_data.__file__)):
        raise ValueError("changed prediction model or evidence")
    weights = load_file(path)
    practice = weights.pop("practice")
    net = inquiry.Filter()
    net.load_state_dict(weights)
    if not all(torch.isfinite(x).all() for x in weights.values()) or practice.shape!=(256,7):
        raise ValueError("invalid check")
    return net.eval().requires_grad_(False),practice,cfg


def fit(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    if args.output.exists() or not 1<=args.steps<=2400:
        raise ValueError("one new bounded fit")
    with safe_open(args.practice,framework="pt") as f:
        cfg = json.loads(f.metadata()["protocol"])
    if (cfg["version"]!=identity(args.forecast) or cfg["split"]!="fit" or
            cfg["collector"]!=file_id(inquiry_data.__file__)):
        raise ValueError("training only")
    data = load_file(args.practice)
    n = cfg["count"]
    if n<128 or any(len(x)!=n for x in data.values()) or cfg["options"]!=int(data["taken"].sum()):
        raise ValueError("truncated samples")
    bank = data["later"][:128,:2].flatten(0,1).contiguous().clone()
    net = inquiry.Filter()
    opt = torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.002)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00025)
    losslog = []
    block = 0.
    for step in range(1,args.steps+1):
        rows = torch.randint(n,(96,))
        q = {name:v[rows] for name,v in data.items()}
        opt.zero_grad(set_to_none=True)
        loss = net.loss(**q)
        if not torch.isfinite(loss):
            raise ValueError("bad loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        plan.step()
        block += float(loss.detach())
        if step%200==0 or step==args.steps:
            segment = block/(((step-1)%200)+1)
            losslog.append([step,segment])
            print(step,round(segment,5),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
            block = 0.
    meta = dict(source=file_id(inquiry.__file__),fit=file_id(__file__),train=cfg,
                training_sha256=file_id(args.practice),seed=args.seed,steps=args.steps,
                trainable=sum(p.numel() for p in net.parameters()),bank_pairs=128)
    save_file(dict(net.state_dict(),practice=bank),args.output,metadata={"study":json.dumps(meta)})
    restored,reference,_ = restore(args.output,args.forecast)
    if not torch.equal(reference,bank) or any(not torch.equal(v,restored.state_dict()[k])
                                             for k,v in net.state_dict().items()):
        raise ValueError("cold mismatch")
    return dict(protocol=meta,loss=losslog,output=file_id(args.output),elapsed=time.monotonic()-start,
                resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for k in ("forecast","practice","output"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--seed",type=int,default=247831)
    cli.add_argument("--steps",type=int,default=2400)
    print(json.dumps(fit(cli.parse_args()),indent=2,allow_nan=False))
