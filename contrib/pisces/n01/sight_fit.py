"""Train a small raw visual transition from read effects with a later action preference."""
import argparse
import json
from pathlib import Path
import time

import torch

from . import sight,sight_data
from .backbone import file_id,resources
from .file_cell import matches,objective,select


@torch.no_grad()
def examine(net,desk):
    a,b,q = desk.signals()
    old = net.sense(a)
    final = net.sense(b,old)
    def measure(v,*,read=True):
        return sight_data.score(net.decide(v,q,read=read),desk)
    return dict(full=measure(final),swap=measure(net.sense(b,old[desk.twins])),
                receipt=measure(net.sense(b,torch.zeros_like(old))),
                ignore_clipboard=measure(net.sense(b,net.sense(a,motion=False))),
                ignore_result=measure(net.sense(b,old,motion=False)),
                first_motion=measure(net.sense(b,net.sense(a,scene=False))),
                no_late_preference=measure(final,read=False),no_update=measure(old),
                clear=measure(torch.zeros_like(final)))


def train(args,fit,dev,seed,only_last=False):
    torch.manual_seed(seed)
    net = sight.Viewer()
    a,b,q = fit.signals()
    da,db,dq = dev.signals()
    if only_last:
        # Last-frame controls use the actual final image, loaded separately.
        a,b = terminal_only(args.fit,fit)
        da,db = terminal_only(args.dev,dev)
    net.center(a,b)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=.0003)
    learning = []
    g = torch.Generator().manual_seed(seed+53)
    for i in range(args.steps):
        indices = torch.randint(len(q),(32,),generator=g)
        proposed = net(a[indices],b[indices],q[indices])
        labels = select(fit.truth,indices)
        loss = objective(proposed,labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if i==0 or (i+1)%100==0 or i+1==args.steps:
            with torch.no_grad():
                learning.append(dict(step=i+1,loss=float(loss.detach()),
                                     batch=matches(proposed,labels).sum(0).tolist(),
                                     dev=sight_data.score(net(da,db,dq),dev)["preferences"]))
    method = "single" if only_last else "all"
    path = args.output/f"{method}-{seed}.safetensors"
    config = dict(seed=seed,steps=args.steps,model=method,parameters=sum(p.numel() for p in net.parameters()),
                  state_bytes=net.c.width*4,source=file_id(__file__),training=fit.info)
    saved = sight.save(net,path,config)
    fresh,_ = sight.read(path)
    data = dict(checkpoint=saved,trace=learning)
    with torch.no_grad():
        data["development"] = (dict(full=sight_data.score(fresh(da,db,dq),dev))
                               if only_last else examine(fresh,dev))
    return data


def terminal_only(root,desk):
    frames = []
    for i in range(desk.info["count"]):
        with sight_data.Image.open(root/str(i)/"3.png") as image:
            x = sight_data.np.asarray(image)
            frames.append(sight.retina(x,x))
    last = torch.stack(frames).repeat_interleave(2,0)
    return torch.zeros_like(last),last


def main(args):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    args.output.mkdir(mode=0o700,exist_ok=False)
    fit = sight_data.load(args.fit,"fit")
    dev = sight_data.load(args.dev,"dev")
    if fit.info["count"]!=48 or dev.info["count"]!=24:
        raise ValueError("unexpected recording sizes")
    waves = []
    for seed in (16033,16039):
        waves.append(train(args,fit,dev,seed))
        waves.append(train(args,fit,dev,seed,True))
    return dict(conditions=waves,dev=dev.info,elapsed=time.perf_counter()-begin,resources=resources(),
                fields=["four classes","both forecasts","selected location","all"],
                scope="New Thunar screen capture. Decision scored from file effects for each of two late preferences.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("fit","dev","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--steps",type=int,default=400)
    print(json.dumps(main(cli.parse_args()),indent=2,allow_nan=False))
