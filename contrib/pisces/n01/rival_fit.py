"""Fit only a new source selector on ordinary outcomes in interleaved streams."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file,load_file

from . import rival_scene,rivals,texture,scan_binding,rival_practice
from .backbone import file_id,resources
from .resident import Resident
from .rival_scene import collect,dialogues
from .rivals import Rivals,previous


def objective(response,target,location=None):
    forecast = F.one_hot(target,num_classes=8)[:,:,:7].float()
    loss = (F.cross_entropy(response.word.flatten(0,1),target.flatten())+
            F.cross_entropy(response.policy.flatten(0,1),target.flatten())+
            F.binary_cross_entropy_with_logits(response.forecast,forecast,
                                                pos_weight=forecast.new_tensor(4.)))
    if location is not None:
        loss = loss+F.cross_entropy(response.scores.flatten(0,1),location.flatten())
    return loss


def summarize(chunks,data):
    label = data.target
    desired = F.one_hot(label,num_classes=8)[:,:,:7].bool()
    word,forecast,policy,scores = (torch.cat([r[j] for r in chunks]) for j in range(4))
    p = word.softmax(-1)
    w = word.argmax(-1)==label
    effect = policy.argmax(-1)==label
    estimate = ((forecast>0)==desired).all(-1)
    pos = scores.argmax(-1)==data.location
    joint = w & effect & estimate
    error = (forecast.sigmoid()-desired.float()).square().mean(-1)
    confident = p.amax(-1)>.9
    q = torch.arange(label.size(1))[None]
    amended = q==data.edited[:,None]
    nonempty = data.edited[:,None]>=0
    masks = dict(all=torch.ones_like(label,dtype=torch.bool),updated=amended,
                 unset=amended & (label==7),dated=amended & (label!=7),
                 trailing=amended & ~data.latest[:,None],elsewhere=nonempty & ~amended,
                 prior=(q%3==0).expand_as(label),peer=(q%3==2).expand_as(label),
                 ordinary=(~nonempty).expand_as(label))
    totals = {}
    for k,mask in masks.items():
        if mask.any():
            totals[k] = dict(n=int(mask.sum()),origin=int(pos[mask].sum()),word=int(w[mask].sum()),
                             forecast=int(estimate[mask].sum()),choice=int(effect[mask].sum()),
                             joint=int(joint[mask].sum()),confident_errors=int((confident & ~w)[mask].sum()),
                             brier=float(error[mask].mean()))
    return totals,joint


@torch.no_grad()
def score(module,decoder,data,table,arm):
    sealed = []
    module.eval()
    for group in torch.arange(len(data.events)).split(64):
        state,q = data.batch(table,group,decoder)
        if arm=="baseline":
            answer = decoder(state,q)
        elif arm=="last":
            answer = previous(decoder,state,q)
        elif arm in ("rivals","static","blank","no_match"):
            answer = module(decoder,state,q,temporal=arm!="static",history=arm!="blank",
                            similarity=arm!="no_match")
        else:
            raise ValueError("unknown arm")
        sealed.append(answer)
    return summarize(sealed,data)


def weights(agent,path):
    with safe_open(path,framework="pt") as f:
        setup = json.loads(f.metadata()["settings"])
    if (setup["reader"]!=file_id(rivals.__file__) or setup["adapter"]!=agent.identity["weights"]
            or setup["decoder"]!=agent.setup["resolver"]):
        raise ValueError("incompatible model")
    if setup.get("projection") and setup["projection"]!=file_id(texture.__file__):
        raise ValueError("incompatible surface")
    if setup.get("scan") and setup["scan"]!=file_id(scan_binding.__file__):
        raise ValueError("incorrect scan")
    net = (scan_binding.ReadAlong if setup.get("scan") else Rivals)(agent.decoder.c)
    net.load_state_dict(load_file(path),strict=True)
    return net.eval().requires_grad_(False),setup


def run(args):
    if args.output.exists() or not 1<=args.steps<=5000 or args.count<32:
        raise ValueError("new training run required")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    agent = Resident(*args.inputs)
    decoder = agent.decoder
    net = (scan_binding.ReadAlong if args.scan else Rivals)(decoder.c)
    reader = texture.WithTexture(agent,args.surface) if args.surface else agent
    samples = list(dialogues("fit",945772,args.count,curriculum=True))
    fit,table = collect(samples,reader)
    if args.switch:
        counter,opposite = collect(rival_practice.counter_updates(samples,86241),reader)
        if not torch.equal(fit.location,counter.location):
            raise ValueError("changed assignment")
    if args.vary:
        other,alternative = collect(rival_practice.vary(samples,86233),reader)
        if not torch.equal(fit.target,other.target) or not torch.equal(fit.location,other.location):
            raise ValueError("practice altered the result")
    dev,check = collect(dialogues("dev",585122,256),reader)
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    if args.average:
        from torch.optim.swa_utils import AveragedModel,get_ema_multi_avg_fn
        teacher = AveragedModel(net,multi_avg_fn=get_ema_multi_avg_fn(.99))
    records = []
    for i in range(1,args.steps+1):
        net.train()
        rows = torch.randint(len(fit.events),(32,))
        batch = fit.batch(table,rows,decoder)
        result = net(decoder,*batch)
        loss = objective(result,fit.target[rows],fit.location[rows] if args.label else None)
        if args.vary:
            # The wording changes. Learn to retrieve the same evidence
            # from its consequences, keeping the value path frozen. Do not
            # train on a wrong value due solely to a reader vocabulary gap.
            alt = net(decoder,*other.batch(alternative,rows,decoder))
            reference = rivals.consume(decoder,batch[0],alt.scores,alt.similarities)
            loss = .5*(loss+objective(reference,other.target[rows],other.location[rows] if args.label else None))
        if args.switch:
            # Two alternate histories. Which message answers the question
            # should transfer even if its content leads to a different day.
            other_state = counter.batch(opposite,rows,decoder)
            switched = net(decoder,*other_state)
            cross_a = rivals.consume(decoder,batch[0],switched.scores,None)
            cross_b = rivals.consume(decoder,other_state[0],result.scores,None)
            alternate = objective(switched,counter.target[rows])
            loss = (2*loss+alternate+objective(cross_a,fit.target[rows])+
                    objective(cross_b,counter.target[rows]))/5.
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if args.average:
            teacher.update_parameters(net)
        if i%100==0 or i==args.steps:
            result,_ = score(teacher.module if args.average else net,decoder,dev,check,"rivals")
            row = dict(step=i,loss=float(loss.detach()),elapsed=time.monotonic()-start,
                       **{k:result[k]["joint"] for k in ("all","updated","unset","trailing","elsewhere")})
            print(i,*[row[k] for k in ("all","updated","unset","trailing")],round(row["elapsed"],2),
                  file=sys.stderr,flush=True)
            records.append(row)
    setup = dict(reader=file_id(rivals.__file__),training=file_id(__file__),
                 extra=file_id(rival_practice.__file__) if args.vary or args.switch else None,
                 alternate=args.switch,paraphrase=args.vary,
                 scan=file_id(scan_binding.__file__) if args.scan else None,average=args.average,
                 source=file_id(rival_scene.__file__),adapter=agent.identity["weights"],
                 decoder=agent.setup["resolver"],label=args.label,steps=args.steps,surface=args.surface,
                 projection=file_id(texture.__file__) if args.surface else None,
                 histories=args.count,seed=args.seed,parameters=sum(p.numel() for p in net.parameters()))
    save_file((teacher.module if args.average else net).state_dict(),args.output,metadata={"settings":json.dumps(setup)})
    deployed,_ = weights(agent,args.output)
    metrics = {arm:score(deployed,decoder,dev,check,arm)[0] for arm in
               ("rivals","baseline","last","blank","no_match","static")}
    return dict(settings=setup,output=file_id(args.output),development=metrics,brief=records,
                resources=resources(),seconds=time.monotonic()-start)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs",nargs=4,type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--steps",type=int,default=800)
    cli.add_argument("--count",type=int,default=4096)
    cli.add_argument("--seed",type=int,default=13687)
    cli.add_argument("--label",action="store_true")
    cli.add_argument("--scan",action="store_true")
    cli.add_argument("--average",action="store_true")
    cli.add_argument("--vary",action="store_true")
    cli.add_argument("--switch",action="store_true")
    cli.add_argument("--surface",choices=("short","mixed","surface"))
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
