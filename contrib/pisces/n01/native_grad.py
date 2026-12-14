"""Trace a single, unrestricted LM loss into the actual earlier semantic writes.

Run on a training history, separate from the cold evaluation. Recompute every
event from visible text. The question is encoded without gradients, avoiding
a direct question-to-collector path. Only the observation probes are leaves.
"""
import argparse
import json
import math
from pathlib import Path
from random import Random
import time

import torch
from torch.nn import functional as F

from .backbone import choice_ids,file_id,load,reset,resources
from .bridge import Passage
from .encounters import WORDS,all_questions,sample
from .event_fit import load_model
from .native import checkpoint
from .native_fit import restore
from .semantic import CHANNELS,Survey


def rms(t):
    if t is None:
        return 0.
    value = float(t.detach().float().square().mean().sqrt())
    if not math.isfinite(value):
        raise ValueError("nonfinite gradient")
    return value


def trace(net,reader,survey,pipe,arrivals,text,reset_state=lambda:None):
    history = net.memory.empty(1)
    inputs = []
    if not 1<=len(arrivals)<=net.c.slots:
        raise ValueError("an in-capacity history required")
    for visible,seconds in arrivals:
        reset_state()
        vectors = survey(pipe,[visible])
        vectors.retain_grad()
        inputs.append(vectors)
        history = net.memory.observe(history,vectors,torch.tensor([seconds]))
    history.retain_grad()
    reset_state()
    with torch.no_grad():
        query = net.memory.project(survey(pipe,[text]),True)[:,None]
    active = net(history,query)
    z = active.context[:,0]
    z.retain_grad()
    reset_state()
    cut = reader(net,pipe,z,[text],read=False)
    # Some checkpointing implementations turn current text embeddings into
    # new leaves, even with every weight frozen. Test connectivity to the
    # *earlier* writes, not the requires_grad flag of the answer itself.
    disconnected = (history,z,survey.initial,survey.write)
    if cut.logits.requires_grad:
        grads = torch.autograd.grad(cut.logits.sum(),disconnected,allow_unused=True)
        if any(g is not None for g in grads):
            raise ValueError("cut language path still connected to an earlier write")
    reset_state()
    response = reader(net,pipe,z,[text])
    response.read_vectors.retain_grad()
    return history,inputs,z,response,cut,active.scores.flatten().detach()


def measure(trace_data,survey,target):
    history,inputs,z,response,cut,weights = trace_data
    # Target attached strictly after processing all messages and the later question.
    loss = F.cross_entropy(response.logits,target)
    start = time.perf_counter()
    loss.backward()
    end = time.perf_counter()
    rows = [[rms(x.grad[:,j]) if x.grad is not None else 0. for j in range(len(CHANNELS))] for x in inputs]
    paths = dict(semantic_initial=rms(survey.initial.grad),semantic_write=rms(survey.write.grad),
                 carry=rms(history.grad),working=rms(z.grad),lm_read=rms(response.read_vectors.grad))
    if min(paths.values())<=0 or not any(row[2]>0 and row[3]>0 for row in rows):
        raise ValueError("one or more broken gradient paths")
    return dict(objective="full-vocabulary language only",loss=float(loss.detach()),
                active_correct=bool(response.logits.argmax(1).eq(target).item()),
                cut_correct=bool(cut.logits.argmax(1).eq(target).item()),
                severed_language_has_gradient_path=False,
                severed_logit_requires_grad=cut.logits.requires_grad,
                severed_test="autograd connectivity to carry, working latent and both earlier probes",
                gradient_rms=paths,channels=CHANNELS,per_event_rms=rows,
                source_probabilities=weights.softmax(0)[-len(rows):].tolist(),
                backward_seconds=round(end-start,4))


def run(args):
    torch.manual_seed(args.seed)
    processor,model,backend = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    checkpoint(model,pipe)
    net,meta = load_model(args.resolver,backend["revision"])
    reader,spec = restore(args.adapter,backend["revision"],file_id(args.resolver))
    survey = Survey(backend["width"],pipe.scale).eval()
    history = sample("fit",Random(args.seed))
    request = all_questions("fit",history,0)[args.index]
    begin = time.perf_counter()
    data = trace(net,reader,survey,pipe,history.observed(),request.text,lambda:reset(model))
    elapsed = time.perf_counter()-begin
    position,event = history.evidence(request)
    target = torch.tensor([choice_ids(pipe.tokenizer,WORDS)[event.day]])
    result = measure(data,survey,target)
    frozen = [sum(x.grad is not None for x in obj.parameters()) for obj in (model,net,reader)]
    if any(frozen):
        raise ValueError("unexpected gradients on fixed parameters")
    return dict(program=file_id(__file__),base=backend,adapter=file_id(args.adapter),
                resolver=file_id(args.resolver),seed=args.seed,question=args.index,correct_event=position,
                arrivals=len(history.messages),carry_bytes=net.c.bytes,forward_seconds=round(elapsed,3),
                frozen_gradient_counts=frozen,updated=False,untruncated=True,resources=resources(),**result)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("resolver",type=Path)
    cli.add_argument("adapter",type=Path)
    cli.add_argument("--seed",type=int,default=46927)
    cli.add_argument("--index",type=int,choices=range(6),default=0)
    cli.add_argument("--threads",type=int,default=3)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
