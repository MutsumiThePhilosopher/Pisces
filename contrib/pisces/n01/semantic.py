"""Frozen per-observation feature stage for the T1b calendar.

The precomputation CLI is for training and development only. At held
evaluation the encoder is run on received messages, never on the questions.
Later queries are embedded in an independent process. Memory contains only
the compressed recurrent state, not these feature tables or token IDs.
"""
from collections import defaultdict
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from torch.nn import functional as F

from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .encounters import pool

CHANNELS = ("words","context","write_mid","write_end")


class Survey(nn.Module):
    """Context-free initial READ, OBS, and continuous WRITE, in causal order.

    Pooling also exposes OBS to a within-step resampler. This is a separate
    experimental factor from the strict WRITE-only bridge in T1a. No state
    from another message reaches this feature extractor in the frozen arm.
    """
    def __init__(self,d,scale,probes=4,seed=55763):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.initial = nn.Parameter(torch.randn(1,probes,d,generator=rng)*scale)
        self.write = nn.Parameter(torch.randn(1,probes,d,generator=rng)*scale)

    def forward(self,pipe,lines,carry=None):
        if not lines:
            raise ValueError("nothing observed")
        n = len(lines)
        base = pipe.embeddings([pipe.prefix]*n)
        content = pipe.embeddings(lines)
        read = self.initial.expand(n,-1,-1) if carry is None else carry
        if read.shape!=(n,*self.initial.shape[1:]):
            raise ValueError("read geometry")
        probe = self.write.expand(n,-1,-1)
        start = base.size(1)+read.size(1)
        end = start+content.size(1)
        x = torch.cat((base,read.to(base.dtype),content,probe.to(base.dtype)),1)
        result = pipe.language(inputs_embeds=x,past_key_values=None,use_cache=False,
                               output_hidden_states=True,return_dict=True)
        if result.past_key_values is not None:
            raise RuntimeError("unexpected state")
        middle = result.hidden_states[len(result.hidden_states)//2]
        summary = (content,middle[:,start:end],middle[:,end:],result.last_hidden_state[:,end:])
        # Average unit directions so a frequent high-norm token cannot
        # drown out an entire short notice in a channel.
        return torch.stack([F.normalize(F.normalize(t.float(),dim=-1).mean(1),dim=-1) for t in summary],1)


def fingerprint(lines):
    raw = json.dumps(lines,ensure_ascii=False,separators=(",",":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def batches(pipe,survey,lines,chunk,verbose=False):
    if chunk<1 or len(set(lines))!=len(lines) or not lines:
        raise ValueError("expected a nonempty, unique pool")
    buckets = defaultdict(list)
    for i,s in enumerate(lines):
        buckets[pipe.tokens([s]).size(1)].append(i)
    rows = [None]*len(lines)
    begin = time.perf_counter()
    done = 0
    for length,items in sorted(buckets.items()):
        for start in range(0,len(items),chunk):
            ids = items[start:start+chunk]
            xs = survey(pipe,[lines[i] for i in ids])
            for i,x in zip(ids,xs,strict=True):
                rows[i] = x.clone().cpu()
            done += len(ids)
        if verbose:
            print("tokens",length,"done",done,len(lines),"seconds",round(time.perf_counter()-begin,2),
                  file=sys.stderr,flush=True)
    data = torch.stack(rows)
    if not torch.isfinite(data).all():
        raise ValueError("nonfinite embedding")
    return data


@dataclass
class Features:
    rows: torch.Tensor
    lines: tuple
    revision: str

    def __post_init__(self):
        n = len(self.lines)
        if self.rows.ndim!=3 or self.rows.shape[:2]!=(n,len(CHANNELS)) or len(set(self.lines))!=n:
            raise ValueError("inconsistent vocabulary")
        self.index = {s:i for i,s in enumerate(self.lines)}

    def vectors(self,lines):
        return self.rows[[self.index[s] for s in lines]]


def read_file(path,split):
    if split not in ("fit","dev"):
        raise ValueError("feature tables are for training and development only")
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["config"])
        if sorted(f.keys())!=["features"]:
            raise ValueError("unexpected training feature")
    observations,queries = pool(split)
    lines = observations+queries
    if (meta["split"]!=split or meta["fingerprint"]!=fingerprint(lines)
            or meta["extractor"]!=file_id(__file__) or meta["channels"]!=list(CHANNELS)):
        raise ValueError("misaligned feature data")
    data = load_file(str(path))["features"]
    if not torch.isfinite(data).all():
        raise ValueError("invalid data")
    return Features(data.float(),lines,meta["revision"])


def run(args):
    if args.output.exists():
        raise FileExistsError("retain prior feature tables")
    processor,model,backend = load(args.model,threads=args.threads)
    reset(model)
    pipe = Passage(model,processor.tokenizer)
    survey = Survey(backend["width"],pipe.scale).eval().requires_grad_(False)
    obs,queries = pool(args.split)
    begin = time.perf_counter()
    lines = obs+queries
    data = batches(pipe,survey,lines,args.batch,True)
    meta = dict(split=args.split,revision=backend["revision"],fingerprint=fingerprint(lines),
                observations=len(obs),queries=len(queries),extractor=file_id(__file__),
                channels=list(CHANNELS),message_shape=list(data.shape[1:]),frozen=True)
    save_file({"features":data},str(args.output),metadata={"config":json.dumps(meta)})
    return dict(protocol=meta,base=backend,resources=resources(),sha256=file_id(args.output),
                seconds=round(time.perf_counter()-begin,3),batch=args.batch,training_cache_bytes=args.output.stat().st_size)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("output",type=Path)
    cli.add_argument("--split",choices=("fit","dev"),required=True)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--batch",type=int,default=8)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
