"""Independent small encoder at inference, with distinct cold write and read roles.

This entry point accepts neither episode labels nor features from the
large language model. The trained small decoder, vocabulary sketch and
tokenizer are immutable deployable parameters. Per-history state consists
of one tensor in the common representation used by the large-model path.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch

from . import lexicon
from .backbone import file_id,resources
from .familiar import small_inputs
from .familiar_fit import restore
from .listen import resolve
from .stream import memory_id,read


class Resident:
    def __init__(self,adapter,table,tokenizer,resolver):
        self.lex,self.tokenizer,book = lexicon.table(table,tokenizer)
        self.net,self.decoder,self.setup = restore(adapter,table,resolver)
        if book["revision"]!=self.setup["revision"] or self.setup["resolver"]!=book["resolver"]:
            raise ValueError("incompatible event views")
        self.mem = self.decoder.memory
        self.identity = dict(revision=self.setup["revision"],method="independent text compression",
                             weights=file_id(adapter),table=self.setup["table"],tokenizer=book["tokenizer"],
                             adapter_parameters=self.setup["surface_parameters"],
                             resident_file_bytes=sum(p.stat().st_size for p in (adapter,table,tokenizer,resolver)))

    @torch.no_grad()
    def vector(self,items,*,question=False):
        if type(question)!=bool:
            raise ValueError("text role")
        tokens = lexicon.encode(self.tokenizer,items)
        kind = torch.full((len(items),),question,dtype=torch.bool)
        return small_inputs(self.net,self.lex,tokens,kind)

    def advance(self,state,events):
        if len(events)!=len(state):
            raise ValueError("one row per history")
        selected = [i for i,e in enumerate(events) if e is not None]
        if not selected:
            return state
        groups = [events[i] for i in selected]
        if any(not isinstance(e,(tuple,list)) or len(e)!=2 or type(e[1]) not in (int,float)
               or not 0<=e[1]<=1.e8 or not math.isfinite(e[1]) for e in groups):
            raise ValueError("expected new observations and elapsed time only")
        value = self.vector([item[0] for item in groups])
        dt = torch.tensor([item[1] for item in groups],dtype=state.dtype)
        aged = self.mem.age(state[selected],dt)
        extra = torch.cat((value,value.new_zeros(len(value),1),value.new_ones(len(value),1)),1)
        revised = torch.cat([aged[:,1:],extra[:,None]],1)
        return state.index_copy(0,torch.tensor(selected),revised)

    def decide(self,state,questions):
        if state.size(0)!=len(questions) or not len(questions):
            raise ValueError("question batch mismatch")
        q = self.vector(questions,question=True)
        return self.decoder(state,q[:,None])


def write(agent,source,output):
    data = json.loads(source.read_bytes())
    if not data or any(not isinstance(x,list) or not 0<len(x)<=agent.mem.c.slots for x in data):
        raise ValueError("bad input")
    start = time.perf_counter()
    state = agent.mem.empty(len(data))
    records = []
    for i in range(max(map(len,data))):
        active = [x[i] if len(x)>i else None for x in data]
        state = agent.advance(state,active)
        records.append(dict(tick=i+1,events=sum(x is not None for x in active),seconds=time.perf_counter()-start))
    if not torch.isfinite(state).all():
        raise ValueError("invalid carry")
    save_file({"state":state.contiguous()},str(output))
    return dict(arrivals=file_id(source),memory=file_id(output),shape=list(state.shape),ticks=records,
                stored_bytes=output.stat().st_size,bytes_per_history=agent.mem.c.bytes,received=sum(map(len,data)))


def respond(agent,source,memory,output):
    state = read(memory,agent.decoder)
    data = json.loads(source.read_bytes())
    if len(data)!=len(state) or any(not isinstance(x,list) or len(x)!=6 for x in data):
        raise ValueError("missing questions")
    # No collapsing identical questions, even within a batch.
    start = time.perf_counter()
    q = agent.vector([x for row in data for x in row],question=True).view(len(state),6,-1)
    tick = time.perf_counter()
    outputs,_ = resolve(agent.decoder,state,q)
    end = time.perf_counter()
    save_file(outputs,str(output))
    return dict(questions=file_id(source),memory=file_id(memory),requests=len(data)*6,
                elapsed=[tick-start,end-tick,0.],outputs=file_id(output))


def percentiles(seconds):
    values = torch.tensor(seconds)*1000
    p = values.quantile(torch.tensor([.5,.95,.99])).tolist()
    return dict(count=len(seconds),median_ms=p[0],p95_ms=p[1],p99_ms=p[2],total_s=sum(seconds))


def timing(agent,n):
    # Throughput and integer-storage costs only. No task score for these examples.
    if n<12:
        raise ValueError("insufficient timing samples")
    texts = ["会议推迟到周五了。","明天几点到公司？","天气预报里没有下雨。","课表暂时没有更新。"]
    state = agent.mem.empty(1)
    writes,decisions = [],[]
    for i in range(n+8):
        s = time.perf_counter()
        state = agent.advance(state,[(texts[i%4],float(i%32))])
        t = time.perf_counter()
        agent.decide(state,["活动最新定在星期几？"])
        u = time.perf_counter()
        if i>=8:
            writes.append(t-s)
            decisions.append(u-t)
    return dict(observation=percentiles(writes),decision=percentiles(decisions),warmups=8,
                process="single torch thread, no cross-event feature cache",state_bytes=agent.mem.c.bytes)


@torch.no_grad()
def run(args):
    if args.output and args.output.exists():
        raise FileExistsError("previous response")
    start = time.perf_counter()
    torch.set_num_threads(1)
    agent = Resident(args.adapter,args.table,args.tokenizer,args.resolver)
    setup = time.perf_counter()-start
    if args.role=="write" and args.input and args.output and not args.memory:
        values = write(agent,args.input,args.output)
    elif args.role=="respond" and args.input and args.output and args.memory:
        values = respond(agent,args.input,args.memory,args.output)
    elif args.role=="timing" and not (args.input or args.output or args.memory):
        values = timing(agent,args.count)
    else:
        raise ValueError("unexpected role or inputs")
    if "transformers" in sys.modules:
        raise RuntimeError("unexpected contextual backbone")
    return dict(source=file_id(__file__),base=agent.identity,resolver=agent.setup["resolver"],
                basis=memory_id(agent.mem),startup_s=setup,resources=resources(),
                transformers_loaded=False,**values)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role",choices=("write","respond","timing"))
    for field in ("adapter","table","tokenizer","resolver"):
        cli.add_argument(field,type=Path)
    for field in ("input","output","memory"):
        cli.add_argument("--"+field,type=Path)
    cli.add_argument("--count",type=int,default=1000)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
