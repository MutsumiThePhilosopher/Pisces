"""Plain visible cues and offline training material for the two-pane experiment."""
import argparse
import json
from pathlib import Path
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from . import file_scene,lexicon
from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .file_scene import NAMES,PREPARE,REPORTS,QUESTION,Scene
from .semantic import Survey,batches,fingerprint


def forms(split):
    if split not in ("fit","dev"):
        raise ValueError("no held feature banks")
    first,second,later = set(),set(),set()
    for i in range(len(NAMES[split])):
        for a in (0,1):
            for b in (0,1):
                for k in range(len(PREPARE[split])):
                    first.add(Scene(split,i,a,b,0,0,(k,0,0)).first())
    for j in range(4):
        for k in range(len(REPORTS[split][j])):
            second.add(Scene(split,0,0,0,j,0,(0,k,0)).notice())
    for a in (0,1):
        for k in range(len(QUESTION[split])):
            later.add(Scene(split,0,0,0,0,a,(0,0,k)).prompt())
    return tuple(tuple(sorted(s)) for s in (first,second,later))


class Cheap:
    def __init__(self,table,tokenizer):
        self.book,self.tokenizer,meta = lexicon.table(table,tokenizer)
        self.tokenizer.model._clear_cache()
        self.tokenizer.model._resize_cache(0)
        self.info = dict(kind="tokens",source=file_id(lexicon.__file__),table=file_id(table),
                         tokenizer=meta["tokenizer"],revision=meta["revision"])

    def __call__(self,lines):
        tokens = lexicon.encode(self.tokenizer,lines)
        features,valid,_ = self.book(tokens,torch.zeros(len(lines),dtype=torch.bool))
        pad = ~valid.unsqueeze(2)
        # A token-only feature control. Scripts, commands and names are never parsed.
        pooled = torch.stack([features.sum(1)/valid.sum(1,keepdim=True),
                              features.masked_fill(pad,-torch.inf).amax(1)],1)
        return F.normalize(pooled,dim=-1)


class Contextual:
    def __init__(self,path,threads,batch):
        processor,self.model,spec = load(path,threads=threads)
        self.pipe = Passage(self.model,processor.tokenizer)
        self.survey = Survey(spec["width"],self.pipe.scale).eval().requires_grad_(False)
        self.batch = batch
        self.info = dict(kind="semantic",revision=spec["revision"],source=file_id(Path(__file__).with_name("semantic.py")))
        self.backend = spec

    def __call__(self,lines):
        reset(self.model)
        distinct = sorted(set(lines))
        ix = {item:j for j,item in enumerate(distinct)}
        result = batches(self.pipe,self.survey,distinct,self.batch)
        return result[[ix[line] for line in lines]]


def encoder(args):
    if args.model and not (args.table or args.tokenizer):
        return Contextual(args.model,args.threads,args.batch)
    if args.table and args.tokenizer and not args.model:
        return Cheap(args.table,args.tokenizer)
    raise ValueError("supply either contextual or lexical features")


def read(path,split):
    groups = forms(split)
    lines = sum(groups,())
    with safe_open(path,framework="pt") as f:
        config = json.loads(f.metadata()["configuration"])
    if (config["material"]!=fingerprint(lines) or config["split"]!=split or
            config["program"]!=file_id(__file__) or config["scene"]!=file_id(file_scene.__file__)):
        raise ValueError("wrong role or material")
    data = load_file(str(path))["data"]
    if len(data)!=len(lines) or data.ndim!=3 or not torch.isfinite(data).all():
        raise ValueError("bad training cache")
    return data,{s:i for i,s in enumerate(lines)},config


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    if args.output.exists():
        raise FileExistsError("preserve training features")
    observe = encoder(args)
    groups = forms(args.split)
    lines = sum(groups,())
    x = observe(lines)
    config = dict(program=file_id(__file__),scene=file_id(file_scene.__file__),encoder=observe.info,
                  split=args.split,material=fingerprint(lines),lengths=list(map(len,groups)),
                  shape=list(x.shape),scope="training and development cues only")
    save_file({"data":x.contiguous()},str(args.output),metadata={"configuration":json.dumps(config)})
    return dict(config=config,backend=getattr(observe,"backend",None),elapsed=time.perf_counter()-start,
                resources=resources(),weights=file_id(args.output))


def options(cli):
    cli.add_argument("--table",type=Path)
    cli.add_argument("--tokenizer",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--threads",type=int,default=1)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    cli.add_argument("--split",choices=("fit","dev"),required=True)
    options(cli)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
