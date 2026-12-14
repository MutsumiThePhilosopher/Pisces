"""Train on two speakers and two subjects without imposing role-specific sensors."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from . import crossed_scene, weave, rivals
from .backbone import file_id,resources
from .crossed_scene import dialect,episodes
from .resident import Resident
from .rival_fit import objective


@dataclass
class Practice:
    pieces: object
    asking: torch.Tensor
    prior: torch.Tensor
    index: torch.Tensor
    dt: torch.Tensor
    right: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    altered: torch.Tensor
    conflict: torch.Tensor

    def read(self,rows,decoder,net,**switches):
        index,inverse = torch.unique(self.index[rows],return_inverse=True)
        x = net.write(self.pieces,index,self.asking[index],self.prior[index],
                      uniform=switches.pop("uniform",False))
        history,questions = x[inverse].chunk(2,1)
        state = decoder.memory.packed(history,self.dt[rows],self.right[rows])
        return net.read(decoder,state,questions,**switches)


@torch.no_grad()
def prepare(agent,pairs):
    cases = [sample for pair in pairs for sample in pair]
    slots = agent.decoder.c.slots
    if not cases or any(len(row.observations)!=slots or len(row.questions)!=slots for row in cases):
        raise ValueError("expected two complete alternatives per context")
    sentences = []
    positions = {}
    kind = []
    labels = []
    for ask in (False,True):
        keys = sorted({t for row in cases for t in
                       (row.questions if ask else [t for t,_ in row.observations])})
        for j in range(0,len(keys),96):
            v = agent.vector(keys[j:j+96],question=ask)
            labels.append(v[:,-agent.decoder.c.rank:].contiguous())
        positions.update({(ask,k):len(sentences)+j for j,k in enumerate(keys)})
        sentences.extend(keys)
        kind.extend([ask]*len(keys))
    pieces = weave.material(agent,sentences)
    index = torch.tensor([[positions[False,t] for t,_ in row.observations]+
                          [positions[True,q] for q in row.questions] for row in cases])
    dt = torch.tensor([[seconds for _,seconds in row.observations] for row in cases])
    present = torch.ones_like(dt,dtype=torch.bool)
    return Practice(pieces,torch.tensor(kind),torch.cat(labels),index,dt,present,
                    torch.tensor([x.sources for x in cases]),torch.tensor([x.labels for x in cases]),
                    torch.tensor([x.changed for x in cases]),torch.tensor([x.contradicts for x in cases]))


def metrics(real,days,peers,conflict,word,forecast,action,source):
    n = len(real)//2
    view = torch.zeros_like(days,dtype=torch.bool).scatter_(1,peers,True)
    correct = (word==days)&(action==days)&(forecast==(days[:,:,None]==torch.arange(7))).all(-1)
    modified = ((word[::2]!=word[1::2])|(action[::2]!=action[1::2])|
                (forecast[::2]!=forecast[1::2]).any(-1))
    true = source==real
    def count(mask):
        return dict(n=int(mask.sum()),evidence=int((mask&true).sum()),joint=int((mask&correct).sum()))
    four = {k:t[view].view(n,4).all(-1) for k,t in (("source",true),("joint",correct))}
    return dict(n=n,source=int(four["source"].sum()),joint=int(four["joint"].sum()),
                complete=int(correct.reshape(n,-1).all(1).sum()),
                unrelated=int((modified&~view[::2]).sum()),elsewhere=count(~view),
                changed=count(view),conflict=count(conflict),pending=count(days==7)),four


@torch.no_grad()
def evaluation(net,decoder,dev,**flags):
    net.eval()
    chunks = [dev.read(group,decoder,net,**flags) for group in torch.arange(len(dev.index)).split(48)]
    x = [torch.cat([item[k] for item in chunks]) for k in range(4)]
    return metrics(dev.source,dev.target,dev.altered,dev.conflict,
                   x[0].argmax(-1),x[1]>0,x[2].argmax(-1),x[3].argmax(-1))[0]


def identity(agent):
    return dict(encoder=file_id(weave.__file__),compare=file_id(rivals.__file__),
                decoder=agent.setup["resolver"],surface=agent.identity["weights"])


def restore(agent,path):
    with safe_open(path,framework="pt") as f:
        info = json.loads(f.metadata()["protocol"])
    if info["identity"]!=identity(agent):
        raise ValueError("incompatible reader")
    net = weave.Model(agent.decoder.c)
    net.load_state_dict(load_file(path))
    return net.eval().requires_grad_(False),info


def run(args):
    if args.output.exists() or not 16<=args.count<=8192 or not 1<=args.steps<=4000 or not 1<=args.batch<=64:
        raise ValueError("a new bounded practice run required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    agent = Resident(*args.inputs)
    decoder = agent.decoder
    net = weave.Model(decoder.c)
    material = episodes(dialect("fit"),15986,args.count)
    varied = None
    if args.rename:
        from . import crossed_practice
        material = crossed_practice.renaming(material,8021)
        varied = file_id(crossed_practice.__file__)
    fit = prepare(agent,material)
    dev = prepare(agent,episodes(dialect("dev"),73763,args.dev))
    print("practice",len(fit.prior),len(dev.prior),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003)
    from torch.optim.swa_utils import AveragedModel,get_ema_multi_avg_fn
    avg = AveragedModel(net,multi_avg_fn=get_ema_multi_avg_fn(.98))
    brief = []
    for tick in range(1,args.steps+1):
        net.train()
        groups = torch.randint(args.count,(args.batch,))
        rows = (groups[:,None]*2+torch.arange(2)[None]).flatten()
        out = fit.read(rows,decoder,net)
        loss = objective(out,fit.target[rows],fit.source[rows] if args.source else None)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        avg.update_parameters(net)
        if tick%100==0 or tick==args.steps:
            result = evaluation(avg.module,decoder,dev)
            brief.append(dict(tick=tick,loss=float(loss.detach()),scores=result))
            print(tick,result["source"],result["joint"],result["elsewhere"]["joint"],
                  round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    meta = dict(identity=identity(agent),training=file_id(__file__),scene=file_id(crossed_scene.__file__),
                parameters=sum(p.numel() for p in net.parameters()),pairs=args.count,batch=args.batch,
                seed=args.seed,steps=args.steps,direct=args.source,renaming=varied)
    save_file(avg.module.state_dict(),args.output,metadata={"protocol":json.dumps(meta)})
    restored,_ = restore(agent,args.output)
    controls = {key:evaluation(restored,decoder,dev,**{key:key=="uniform"})
                for key in ("ordered","content","meaning","prior","uniform")}
    return dict(protocol=meta,practice=brief,comparisons=controls,weights=file_id(args.output),
                elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs",nargs=4,type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--count",type=int,default=4096)
    cli.add_argument("--dev",type=int,default=192)
    cli.add_argument("--steps",type=int,default=800)
    cli.add_argument("--batch",type=int,default=12)
    cli.add_argument("--seed",type=int,default=11475)
    cli.add_argument("--source",action="store_true")
    cli.add_argument("--rename",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
