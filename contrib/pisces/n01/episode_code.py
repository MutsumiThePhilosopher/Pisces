"""Frozen Qwen activations of attributable, actually committed events.

One event at a time, never the next event. The cue at position i is causal
and the reconstruction label is token i+1. Labels never enter a predictive
write. Recalling what a speaker said does not establish what was true.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save,load_file

from . import activities as a,backbone
from .conjecture import canonical,digest


FORMAT = "archival-activation/1"
SEGMENTS = 4
SAMPLES = 3
LIMIT = 192


def select(e):
    """A general provenance boundary. No actuator, app or topic-specific cases."""
    x = e["value"]
    if e["source"] in (a.ACTOR,a.INNER):
        data = {k:v for k,v in x["request"].items() if k!="refs" and v not in (None,"",[],{})}
    elif e["source"]==a.REPORT:
        data = {k:x[k] for k in ("tool","status","result") if k in x}
    else:
        raise ValueError("not a committed episode")
    return data


def chronology(trace):
    return [e for e in trace.events if e["source"] in (a.ACTOR,a.INNER,a.REPORT)]


def facts(obj,path=(),depth=0):
    if depth<2 and type(obj)==dict:
        for k,v in obj.items():
            yield from facts(v,(*path,k),depth+1)
    elif path:
        yield ".".join(path),canonical(obj).replace("<|","＜｜")


@dataclass(frozen=True)
class Passage:
    source: str
    ids: tuple
    offsets: tuple
    fields: tuple
    body: int

    @property
    def seal(self):
        return digest(vars(self))


def passage(tokenizer,source,body):
    """Separate tokenizer calls keep a withheld value out of the cue."""
    def tokens(s):
        return tokenizer.encode(s,add_special_tokens=False)
    ids = tokens("原始记录（来源 "+source+"）\n")
    start = len(ids)
    choices = []
    for key,value in facts(body):
        prefix = tokens(key+"=")
        label = tokens(value[1:-1] if value.startswith('"') and value.endswith('"') else value)
        if not label:
            continue
        pos = len(ids)+len(prefix)
        if pos>=LIMIT:
            break
        choices.append((pos,key))
        ids.extend(prefix+label+tokens("\n"))
        if len(ids)>=LIMIT:
            break
    if len(ids)==start:
        ids.extend(tokens("{}"))
    ids = ids[:LIMIT]
    if len(choices)>SAMPLES:
        choices = [choices[i*(len(choices)-1)//(SAMPLES-1)] for i in range(SAMPLES)]
    return Passage(source,tuple(ids),tuple(i for i,_ in choices),tuple(k for _,k in choices),start)


def pool(hidden,body,size):
    part = hidden[body:size]
    return torch.cat((F.adaptive_avg_pool1d(part.float().T,SEGMENTS).T.to(part.dtype),part[-1:]))


@torch.no_grad()
def extract(language,items,pad):
    """Only right padding. Causal upper-triangle masking gives identical prefixes."""
    captures = []
    handle = language.layers[-1].post_attention_layernorm.register_forward_pre_hook(
        lambda _,args:captures.append(args[0]))
    try:
        n = max(len(p.ids) for p in items)
        ids = torch.tensor([list(p.ids)+[pad]*(n-len(p.ids)) for p in items],
                           device=language.embed_tokens.weight.device)
        out = language(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
        before, = captures
        rows = []
        for i,p in enumerate(items):
            positions = [j-1 for j in p.offsets]+[0]*(SAMPLES-len(p.offsets))
            target = [p.ids[j] for j in p.offsets]+[-100]*(SAMPLES-len(p.offsets))
            rows.append((pool(out[i],p.body,len(p.ids)).cpu().clone(),
                         before[i,positions].cpu().clone(),torch.tensor(target)))
        return rows
    finally:
        handle.remove()


@dataclass
class Bank:
    meta: dict
    values: dict

    def __post_init__(self):
        if self.meta["format"]!=FORMAT:
            raise ValueError("incompatible episode encoding")
        self.index = {k:i for i,k in enumerate(self.meta["events"])}
        if len(self.index)!=len(self.meta["events"]) or any(
                len(t)!=len(self.index) for t in self.values.values()):
            raise ValueError("unbound activation")

    def save(self,path):
        if path.parent.stat().st_mode&0o077:
            raise PermissionError("private feature directory required")
        h = torch.frombuffer(bytearray(canonical(self.meta).encode()),dtype=torch.uint8)
        with path.open("xb") as f:
            f.write(save({"meta":h,**self.values}))

    @classmethod
    def read(cls,path):
        if path.is_symlink() or path.stat().st_mode&0o077:
            raise PermissionError("private features required")
        values = load_file(str(path))
        return cls(json.loads(values.pop("meta").numpy().tobytes()),values)

    def validate(self,trace):
        data = chronology(trace)[:len(self.index)]
        if (self.meta["revision"]!=trace.header["revision"] or
                self.meta["events"]!=[e["uid"] for e in data] or
                self.meta["payloads"]!=[e["payload"] for e in data]):
            raise ValueError("different committed episode or model")
        return data


def build(trace,processor,model,limit=None,batch=6,previous=None):
    events = chronology(trace)[:limit]
    tokenizer = processor.tokenizer
    inputs = [passage(tokenizer,e["source"],select(e)) for e in events]
    rows = [None]*len(events)
    seen = {}
    if previous is not None:
        previous.validate(trace)
        for i,p in enumerate(inputs[:len(previous.index)]):
            if previous.meta["passages"][i]!=p.seal:
                raise ValueError("changed episode representation")
            seen[p.seal] = tuple(previous.values[k][i] for k in ("content","cue","target"))
    distinct = {p.seal:p for p in inputs if p.seal not in seen}
    todo = sorted(distinct.values(),key=lambda p:len(p.ids))
    start = time.monotonic()
    for first in range(0,len(todo),batch):
        group = todo[first:first+batch]
        features = extract(model.model.language_model,group,tokenizer.pad_token_id)
        for p,row in zip(group,features,strict=True):
            seen[p.seal] = row
        if first%(10*batch)==0 or first+batch>=len(todo):
            print(canonical(dict(unique=len(todo),done=first+len(group),
                  seconds=round(time.monotonic()-start,2),length=len(group[-1].ids),
                  **backbone.resources())),flush=True)
    rows = [seen[p.seal] for p in inputs]
    bank = Bank(dict(format=FORMAT,revision=trace.header["revision"],events=[e["uid"] for e in events],
                     payloads=[e["payload"] for e in events],passages=[p.seal for p in inputs],
                     fields=[p.fields for p in inputs],lengths=[len(p.ids) for p in inputs]),
                {k:torch.stack([row[i] for row in rows])
                 for i,k in enumerate(("content","cue","target"))})
    if not all(torch.isfinite(x).all() for x in bank.values.values()):
        raise ValueError("invalid memory")
    return bank


def main():
    from .actual_trace import Trace
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("trace",type=Path)
    ap.add_argument("language",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--batch",type=int,default=6)
    ap.add_argument("--threads",type=int,default=1)
    ap.add_argument("--limit",type=int)
    ap.add_argument("--previous",type=Path)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    trace = Trace.read(args.trace)
    previous = Bank.read(args.previous) if args.previous else None
    processor,model,info = backbone.load(args.language,threads=args.threads)
    if trace.header["revision"]!=info["revision"] or info["trainable"]:
        raise ValueError("frozen original model required")
    print(canonical({k:info[k] for k in ("model","width","depth","trainable","load_s")}),flush=True)
    bank = build(trace,processor,model,args.limit,args.batch,previous)
    bank.save(args.output)
    rows = Bank.read(args.output).validate(trace)
    print(canonical(dict(writes=len(rows),samples=int((bank.values["target"]!=-100).sum()),
                         bytes=args.output.stat().st_size,digest=sha256(args.output.read_bytes()).hexdigest(),
                         **backbone.resources())))


if __name__=="__main__":
    main()
