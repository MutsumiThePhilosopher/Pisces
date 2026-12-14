"""Train native-language reads and action revisions from prior working states.

A frozen resolver creates latents from training histories only. Only this
small interface is optimized here. The separate gradient audit recomputes
actual semantic writes without truncated history or detached tensors.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from . import native
from .backbone import load,reset,resources,file_id,choice_ids
from .bridge import Passage
from .encounters import WORDS
from .event_data import pack,training
from .event_fit import load_model,projected
from .semantic import read_file


class Prior:
    """Group training episodes by the same current question and vary past experience."""
    def __init__(self,model,features,use_lessons,seed,histories):
        if use_lessons:
            from .lessons import sampled
            source = sampled
        else:
            source = training
        design = pack(source(seed,histories),features.index,model.c.slots)
        self.x,self.q = design.inputs(*projected(model,features),model.memory)
        self.features = features
        self.by_text = defaultdict(lambda:defaultdict(list))
        for i,items in enumerate(design.question.tolist()):
            for j,k in enumerate(items):
                self.by_text[k][int(design.target[i,j])].append((i,j))
        self.pool = [k for k,v in self.by_text.items() if len(v)>=6]
        self.pending = [k for k in self.pool if len(self.by_text[k])==8]
        if not self.pending:
            raise ValueError("insufficient training support for a deferral")

    def get(self,rng,batch,iteration):
        k = rng.choice(self.pending if iteration%4==0 else self.pool)
        rows = self.by_text[k]
        options = list(rows)
        yy = []
        while len(yy)<batch:
            rng.shuffle(options)
            yy += options
        yy = yy[:batch]
        picked = [rng.choice(rows[y]) for y in yy]
        x = self.x[[i for i,_ in picked]]
        q = torch.stack([self.q[i,j] for i,j in picked])
        return x,q[:,None],[self.features.lines[k]]*batch,torch.tensor(yy,dtype=torch.long)


def compute(result,y,ids):
    # These labels are attached only after both utterance and action logits exist.
    language = F.cross_entropy(result.logits,ids[y])
    rows = F.one_hot(y,len(ids)).float()[:,:-1]
    pages = F.binary_cross_entropy_with_logits(result.prediction,rows)
    move = F.cross_entropy(result.policy,y)
    loss = language+.75*pages+.75*move
    correct = result.logits.argmax(1)==ids[y]
    prediction = ((result.prediction>0)==rows.bool()).all(1)
    chosen = result.policy.argmax(1)==y
    counts = [int(x.sum()) for x in (correct,prediction,chosen,correct&prediction&chosen)]
    return loss,counts


def restore(path,revision,resolver_hash):
    with safe_open(path,framework="pt") as f:
        data = json.loads(f.metadata()["config"])
    if (data["base"]["revision"]!=revision or data["resolver"]!=resolver_hash or
            data["interface"]!=file_id(native.__file__)):
        raise ValueError("different backbone, representation or read path")
    adapter = native.Interface(native.NativeSpec(**data["layout"]))
    adapter.load_state_dict(load_file(str(path)),strict=True)
    return adapter.eval().requires_grad_(False),data


def run(args):
    rng = Random(args.seed)
    torch.manual_seed(args.seed)
    args.folder.mkdir(mode=0o700,exist_ok=False)
    data = read_file(args.training,"fit")
    fixed,metadata = load_model(args.resolver,data.revision)
    if args.lessons:
        from .lessons import attach
        data = attach(args.lessons,data)
    torch.set_num_threads(args.threads)
    examples = Prior(fixed,data,bool(args.lessons),args.history_seed,args.histories)
    processor,model,base = load(args.model,threads=args.threads)
    if base["revision"]!=data.revision:
        raise ValueError("different semantic basis")
    reset(model)
    pipe = Passage(model,processor.tokenizer)
    if args.checkpoint:
        native.checkpoint(model,pipe)
    config = native.NativeSpec(base["width"],fixed.c.hidden,pipe.scale)
    reader = native.Interface(config)
    opt = torch.optim.AdamW(reader.parameters(),lr=args.rate,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=args.rate*.25)
    ids = torch.tensor(choice_ids(pipe.tokenizer,WORDS))
    info = dict(base=base,resolver=file_id(args.resolver),layout=asdict(config),steps=args.steps,
                training_bank=file_id(args.training),lessons=file_id(args.lessons) if args.lessons else None,
                interface=file_id(native.__file__),program=file_id(__file__),batch=args.batch,
                seed=args.seed,histories=args.histories,history_seed=args.history_seed,rate=args.rate,
                answer_ids=ids.tolist(),trainable=sum(x.numel() for x in reader.parameters()),
                optimizer="AdamW cosine",checkpoint=args.checkpoint,loss_weights=[1,.75,.75],
                n_questions=len(examples.pool),n_balanced=len(examples.pending),device="cpu",
                regime="Frozen Survey + temporal resolver. Only native read, write and feedback are optimized.",
                metrics=["first_token","all_seven_pages","selected","joint"])
    (args.folder/"protocol.json").write_text(json.dumps(info,indent=2))
    start = time.perf_counter()
    rows,checkpoints,summary = [],[],[]
    for step in range(1,args.steps+1):
        opt.zero_grad(set_to_none=True)
        state,q,text,y = examples.get(rng,args.batch,step)
        latent = fixed(state,q).context[:,0]
        reset(model)
        result = reader(fixed,pipe,latent,text)
        loss,counts = compute(result,y,ids)
        loss.backward()
        if any(p.grad is not None for p in model.parameters()) or any(p.grad is not None for p in fixed.parameters()):
            raise RuntimeError("frozen components received parameter gradients")
        norm = torch.nn.utils.clip_grad_norm_(reader.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        rows.append(dict(step=step,counts=counts,loss=float(loss.detach()),gradient=float(norm)))
        if step<=2 or step%5==0:
            print(step,round(rows[-1]["loss"],4),counts,round(time.perf_counter()-start,1),file=sys.stderr,flush=True)
        if step%args.interval==0 or step==args.steps:
            block = rows[-((step-1)%args.interval+1):]
            summary.append(dict(step=step,seconds=round(time.perf_counter()-start,2),n=len(block)*args.batch,
                                counts=list(map(sum,zip(*(r["counts"] for r in block)))),resources=resources()))
            target = args.folder/f"read-{step:04d}.safetensors"
            save_file(reader.state_dict(),str(target),metadata={"config":json.dumps(dict(info,step=step))})
            checkpoints.append((target.name,file_id(target)))
            (args.folder/"log.json").write_text(json.dumps(dict(rows=rows,blocks=summary,checkpoints=checkpoints)))
    return dict(protocol=info,blocks=summary,checkpoints=checkpoints,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("training",type=Path)
    cli.add_argument("resolver",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--lessons",type=Path)
    cli.add_argument("--steps",type=int,default=120)
    cli.add_argument("--interval",type=int,default=30)
    cli.add_argument("--batch",type=int,default=4)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--seed",type=int,default=83003)
    cli.add_argument("--history-seed",type=int,default=45333)
    cli.add_argument("--histories",type=int,default=2048)
    cli.add_argument("--rate",type=float,default=.001)
    cli.add_argument("--checkpoint",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
