"""Measure the joint old-impression and new-observation WRITE.

The only incoming memory is a batch of continuous views from the preceding
step. For learning we can tabulate the finite prefix transformations on the
training directions. The held actor must encode each received input afresh.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch.nn import functional as F

from . import manifold,native,revision_news
from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .native_fit import restore
from .semantic import fingerprint


def codebook(path,resolver):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["protocol"])
        if (meta["resolver"]!=file_id(resolver) or meta["program"]!=file_id(manifold.__file__)
                or meta["answers_accessed"] or f.keys()!=["centers"]):
            raise ValueError("incompatible training states")
        x = f.get_tensor("centers")
    if x.shape!=(16,64) or not x.isfinite().all() or x.norm(dim=1).min()<=0:
        raise ValueError("incompatible read directions")
    return x


def nearest(prior,centers):
    if (prior.ndim!=2 or not prior.isfinite().all() or prior.size(1)!=centers.size(1)
            or not prior.norm(dim=1).min()>0):
        raise ValueError("expected nonzero current states")
    return (F.normalize(prior)@F.normalize(centers).T).argmax(1)


def channels(pipe,adapter,old,notices):
    if not len(old) or len(old)!=len(notices) or old.shape!=(len(notices),adapter.c.hidden):
        raise ValueError("one unlabeled notice and one prior state")
    first = pipe.embeddings([pipe.prefix]*len(old))
    observed = pipe.embeddings(notices)
    cue = adapter.project(old).to(first.dtype)
    writes = (adapter.writers*adapter.c.scale).expand(len(old),-1,-1).to(first.dtype)
    seq = torch.cat((first,cue,observed,writes),1)
    response = pipe.language(inputs_embeds=seq,past_key_values=None,use_cache=False,
                             return_dict=True,output_hidden_states=True)
    if response.past_key_values is not None:
        raise ValueError("unexpected semantic cache")
    k = writes.size(1)
    def summarize(t):
        return F.normalize(F.normalize(t[:,-k:].float(),dim=-1).mean(1),dim=-1)
    mid = response.hidden_states[len(response.hidden_states)//2]
    return torch.stack((summarize(mid),summarize(response.last_hidden_state)),1)


def measure(pipe,model,adapter,centers,queries,batch,*,progress=False):
    """Queries list only (early state index, visible notice); -1 is a cut."""
    if (not queries or batch<1 or any(type(i)!=int or not -1<=i<len(centers)
                                      or type(s)!=str or not s or len(s)>160 for i,s in queries)):
        raise ValueError("invalid acquisition inputs")
    pool = defaultdict(list)
    started = time.monotonic()
    for center,s in sorted(set(queries)):
        pool[pipe.tokens([s]).size(1)].append((center,s))
    lookup = {}
    extra = torch.cat([centers,centers.new_zeros(1,centers.size(1))])
    total = calls = 0
    for width,group in sorted(pool.items()):
        for k in range(0,len(group),batch):
            selected = group[k:k+batch]
            ix,text = zip(*selected,strict=True)
            reset(model)
            result = channels(pipe,adapter,extra[list(ix)],list(text))
            for j,query in enumerate(selected):
                lookup[query] = result[j].clone()
            calls += 1
            total += len(selected)*(width+adapter.c.read+adapter.c.write+pipe.tokens([pipe.prefix]).size(1))
        if progress:
            print(width,len(group),len(lookup),round(time.monotonic()-started,2),file=sys.stderr,flush=True)
    data = torch.stack([lookup[q] for q in queries])
    if not data.isfinite().all():
        raise ValueError("invalid response")
    return data,dict(visible=len(queries),distinct=len(lookup),computed_tokens=total,
                     calls=calls,elapsed=time.monotonic()-started)


def pin(args,spec):
    return dict(resolver=file_id(args.resolver),directions=file_id(args.directions),
                adapter=file_id(args.adapter),native=file_id(native.__file__),
                program=file_id(__file__),vocabulary=file_id(revision_news.__file__),revision=spec["revision"])


def cached(path,split):
    if split not in ("fit","dev"):
        raise ValueError("no frozen test features")
    with safe_open(path,framework="pt") as f:
        m = json.loads(f.metadata()["record"])
        data = f.get_tensor(split)
    words = revision_news.alphabet(split)
    if (m["identity"]["program"]!=file_id(__file__) or m["identity"]["native"]!=file_id(native.__file__)
            or m["identity"]["vocabulary"]!=file_id(revision_news.__file__)
            or m[split]["digest"]!=fingerprint(words) or data.shape!=(17,len(words),2,m["base"]["width"])
            or not data.isfinite().all()):
        raise ValueError("wrong training material")
    return data,m


@torch.inference_mode()
def run(args):
    if args.output.exists() or args.batch<1:
        raise ValueError("new capture and positive batch required")
    centers = codebook(args.directions,args.resolver)
    processor,model,spec = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    reader,_ = restore(args.adapter,spec["revision"],file_id(args.resolver))
    tables = {}
    meta = dict(base=spec,identity=pin(args,spec),batch=args.batch)
    for split in ("fit","dev"):
        words = revision_news.alphabet(split)
        queries = [(i,text) for i in [*range(len(centers)),-1] for text in words]
        features,timing = measure(pipe,model,reader,centers,queries,args.batch,progress=True)
        tables[split] = features.unflatten(0,(len(centers)+1,len(words)))
        meta[split] = dict(digest=fingerprint(words),**timing)
    save_file(tables,args.output,metadata={"record":json.dumps(meta,allow_nan=False)})
    return dict(**meta,resources=resources(),digest=file_id(args.output))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("model","resolver","adapter","directions","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--batch",type=int,default=12)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
