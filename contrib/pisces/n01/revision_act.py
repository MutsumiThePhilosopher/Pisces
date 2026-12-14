"""Three cold roles: recall a prior, integrate a follow-up, then take a position.

Separate files transfer only finite latent views. A distinct evaluator owns
timestamps, episode pairing, ground truth and the subsequent application.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import manifold,revision,revision_capture
from .backbone import choice_ids,file_id,load,reset,resources
from .bridge import Passage
from .encounters import WORDS
from .event_fit import load_model
from .file_grains import Glyphs
from .listen import choice_scores
from .native_fit import restore
from .semantic import Survey,batches
from .stream import read


def validate(lines,n):
    if type(lines)!=list or len(lines)!=n or not n or any(type(s)!=str or not s or len(s)>160 for s in lines):
        raise ValueError("current plain messages only")


def load_views(path):
    with safe_open(path,framework="pt") as f:
        if f.metadata() or not f.keys():
            raise ValueError("views only")
        data = {k:f.get_tensor(k) for k in f.keys()}
    n = len(next(iter(data.values())))
    if any(x.shape!=(n,64) or x.dtype!=torch.float32 or not torch.isfinite(x).all() for x in data.values()):
        raise ValueError("unbounded state")
    return data


def recover(pipe,model,args,base):
    reader,_ = load_model(args.resolver,base["revision"])
    memory = read(args.prior,reader)
    questions = json.loads(args.current.read_bytes())
    validate(questions,len(memory))
    distinct = sorted(set(questions))
    reset(model)
    x = Survey(base["width"],pipe.scale).eval().requires_grad_(False)
    vectors = batches(pipe,x,distinct,args.batch)
    q = reader.memory.project(vectors,True)
    cue = q[[distinct.index(w) for w in questions]][:,None]
    out = reader(memory,cue).context[:,0].contiguous()
    return {"initial":out},dict(questions=len(distinct),episodes=len(memory))


def exchange(pipe,model,args,base):
    incoming = load_views(args.prior)
    if set(incoming)!={"initial"} or not args.weights:
        raise ValueError("one prior view only")
    old = incoming["initial"]
    updates = json.loads(args.current.read_bytes())
    validate(updates,len(old))
    pin = revision_capture.pin(args,base)
    cues = revision_capture.codebook(args.directions,args.resolver)
    lookup = revision_capture.nearest(old,cues)
    adapter,_ = restore(args.adapter,base["revision"],pin["resolver"])
    priority = list(zip(lookup.tolist(),updates,strict=True))
    neutral = [(-1,w) for w in updates]
    captured,totals = revision_capture.measure(pipe,model,adapter,cues,priority+neutral,args.batch,progress=True)
    full,independent = captured.split(len(old))
    data = dict(unchanged=old.clone(),compressed=cues[lookup].clone())
    notes = {}
    for k,path in enumerate(args.weights):
        net,spec = revision.restore(path,pin)
        name = "m"+str(k)
        notes[name] = dict(method=net.c.kind,seed=spec["training"]["seed"],weights=file_id(path))
        if net.c.kind=="strict":
            complete,cut = net(full),net(independent)
        else:
            visible = Glyphs()(updates) if net.c.kind=="glyph" else independent
            complete,cut = net(visible,old),net(visible,torch.zeros_like(old))
        data[name] = complete.contiguous().clone()
        data[name+"_cut"] = cut.contiguous().clone()
    extra = None
    if args.effects:
        from . import revision_matrix
        fitted = revision_matrix.restore(args.effects,pin)
        branches = fitted.controls(full,independent,old,Glyphs()(updates))
        torch.testing.assert_close(fitted.strict(full),branches["matrix"])
        data.update({k:v.contiguous().clone() for k,v in branches.items()})
        extra = dict(method=file_id(revision_matrix.__file__),weights=file_id(args.effects))
    return data,dict(training=notes,acquired=totals,identity=pin,effects=extra)


def native(pipe,model,reader,adapter,views,question,batch):
    # Only complete equality of the continuous input permits a common pass.
    z,index = views.unique(dim=0,return_inverse=True)
    ids = torch.tensor(choice_ids(pipe.tokenizer,WORDS))
    words = []
    for j,chunk in enumerate(z.split(batch)):
        reset(model)
        reply = adapter(reader,pipe,chunk,[question]*len(chunk),revise=False)
        words.append(choice_scores(reply.logits,ids))
        if j%12==0:
            print("language",j,len(z),file=sys.stderr,flush=True)
    return {key:torch.cat([r[key] for r in words])[index].contiguous() for key in words[0]},len(z)


def answer(pipe,model,args,base):
    data = load_views(args.prior)
    questions = json.loads(args.current.read_bytes())
    validate(questions,len(next(iter(data.values()))))
    if len(set(questions))!=1:
        raise ValueError("one common late cue")
    reader,_ = load_model(args.resolver,base["revision"])
    adapter,_ = restore(args.adapter,base["revision"],file_id(args.resolver))
    adapter,pin = manifold.mount(adapter,args.smooth,args.resolver)
    fields = {}
    for key,value in data.items():
        head = revision.decode(reader,value)
        fields[key+".short"] = head.word.argmax(-1)
        fields[key+".pages"] = head.pages.sigmoid()
        fields[key+".action"] = head.action.argmax(-1)
    include = args.voices or sorted(data)
    if not include or len(set(include))!=len(include) or not set(include)<=data.keys():
        raise ValueError("unknown or repeated speech condition")
    latents = torch.cat([data[key] for key in include])
    output,n = native(pipe,model,reader,adapter,latents,questions[0],args.batch)
    for label,values in output.items():
        for key,block in zip(include,values.chunk(len(include)),strict=True):
            fields[key+"."+label] = block.contiguous().clone()
    return fields,dict(voices=include,observations=len(questions),requests=len(latents),distinct=n,
                       adapter=file_id(args.adapter),smoothing=pin,second_revision=False)


@torch.no_grad()
def run(args):
    start = time.monotonic()
    if args.output.exists() or not 1<=args.batch<=32:
        raise ValueError("new output and positive batch required")
    processor,model,base = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    role = {"recover":recover,"exchange":exchange,"answer":answer}[args.role]
    data,extra = role(pipe,model,args,base)
    if not data or any(not x.isfinite().all() for x in data.values()):
        raise ValueError("nonfinite output")
    save_file(data,args.output)
    if role!=answer:
        load_views(args.output)
    return dict(role=args.role,source=file_id(__file__),base=base,files=dict(prior=file_id(args.prior),
                current=file_id(args.current),output=file_id(args.output),resolver=file_id(args.resolver)),
                details=extra,bytes_per_view=256 if role!=answer else None,fields=sorted(data),
                elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role",choices=("recover","exchange","answer"))
    for key in ("model","resolver","prior","current","output"):
        cli.add_argument(key,type=Path)
    for key in ("directions","adapter","smooth","effects"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--voices",nargs="+")
    cli.add_argument("--weights",type=Path,nargs="+")
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--batch",type=int,default=12)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
