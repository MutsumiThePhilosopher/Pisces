"""Independent later-question process. No data about earlier stimuli or target roles."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch

from . import native
from .backbone import choice_ids,file_id,load,reset,resources
from .bridge import Passage
from .encounters import WORDS
from .event_fit import load_model
from .event_score import Outcome
from .native_fit import restore
from .semantic import Survey,batches
from .stream import memory_id,read


def choice_scores(logits,ids):
    # Keep the mass on the eight task words *without* redistributing the
    # probability of any other token. Record the forced baseline separately.
    full = logits.float().softmax(-1)
    high,selected = full.max(-1)
    member = selected[:,None].eq(ids[None])
    raw = torch.where(member.any(-1),member.long().argmax(-1),-1)
    return {"choice":logits[:,ids].float().softmax(-1),"token":raw,"confidence":high,
            "mass":full[:,ids],"actual_id":selected}


def language(reader,resolver,pipe,context,text,ids,batch):
    """Only arguments are the already-read latent, question and model.

    No task index enters a model. For a severed READ, the language output
    and WRITE vector depend only on the question. Compute them once per
    distinct question, then explicitly apply the feedback for every latent.
    """
    n,k,h = context.shape
    questions = [item for row in text for item in row]
    z = context.flatten(0,1)
    if len(questions)!=len(z) or batch<1:
        raise ValueError("invalid alignment or batch")
    length_groups = defaultdict(list)
    for j,prompt in enumerate(questions):
        length_groups[pipe.tokens([prompt+"请只写星期几，无法确定就写未知。"]).size(1)].append(j)
    out = {}
    def save(arm,indices,fields):
        for key,x in fields.items():
            if not torch.isfinite(x).all():
                raise ValueError("invalid output")
            name = arm+"."+key
            if name not in out:
                out[name] = x.new_empty((len(questions),*x.shape[1:]))
            out[name][indices] = x
    for length,group in sorted(length_groups.items()):
        for start in range(0,len(group),batch):
            indices = group[start:start+batch]
            lines = [questions[j] for j in indices]
            reply = reader(resolver,pipe,z[indices],lines)
            fields = choice_scores(reply.logits,ids)
            fields.update(pages=reply.prediction.sigmoid(),action=reply.policy.argmax(-1))
            save("native",indices,fields)
        print("native",length,len(group),file=sys.stderr,flush=True)
    repeated = defaultdict(list)
    for j,text in enumerate(questions):
        repeated[text].append(j)
    for line,indices in repeated.items():
        row = z[indices]
        empty = torch.zeros_like(row[:1])
        blank = reader(resolver,pipe,empty,[line],read=False)
        prior = choice_scores(blank.logits,ids)
        common = {k:v.expand(len(indices),*v.shape[1:]) for k,v in prior.items()}
        for arm in ("clear","cut_read"):
            base = torch.zeros_like(row) if arm=="clear" else row
            delta = reader.down(blank.write_vectors.float().mean(1)).expand_as(base)
            gain = reader.gate(torch.cat((delta,base),1)).sigmoid()
            scene = base+gain*delta
            prediction = resolver.predict(scene).sigmoid()
            policy = resolver.policy(torch.cat((scene,prediction),1))
            save(arm,indices,dict(common,pages=prediction,action=policy.argmax(-1)))
    return {name:t.reshape(n,k,*t.shape[1:]).contiguous() for name,t in out.items()}


def resolve(net,state,q):
    result = {}
    def store(name,values):
        fields = Outcome.from_network(values)
        for key,arr in zip(("choice","pages","action","source"),
                           (fields.word,fields.prediction,fields.action,fields.source)):
            if not torch.isfinite(arr).all():
                raise ValueError("invalid forecast")
            result[name+"."+key] = arr.contiguous()
    ordinary = net(state,q)
    store("base",ordinary)
    store("zero",net(torch.zeros_like(state),q))
    store("no_time",net(state,q,time=False))
    store("no_similarity",net(state,q,similarity=False))
    return result,ordinary.context


@torch.no_grad()
def run(args):
    if args.output.exists():
        raise FileExistsError("preserve prior responses")
    queries = json.loads(args.later.read_text())
    if not queries or any(not isinstance(row,list) or len(row)!=6 or any(
            not isinstance(q,str) or not q for q in row) for row in queries):
        raise ValueError("six plain questions per memory required")
    processor,model,base = load(args.model,threads=args.threads)
    reset(model)
    pipe = Passage(model,processor.tokenizer)
    collector = Survey(base["width"],pipe.scale).eval().requires_grad_(False)
    net,meta = load_model(args.resolver,base["revision"])
    state = read(args.memory,net)
    if len(state)!=len(queries):
        raise ValueError("misaligned questions")
    begin = time.perf_counter()
    distinct = sorted(set(item for row in queries for item in row))
    key = {q:i for i,q in enumerate(distinct)}
    current = batches(pipe,collector,distinct,args.batch)
    projected = net.memory.project(current,True)
    q = projected[torch.tensor([[key[item] for item in row] for row in queries])]
    t0 = time.perf_counter()
    responses,context = resolve(net,state,q)
    then = time.perf_counter()
    details = {}
    if args.codebook and not args.native:
        raise ValueError("smoothing requires an active native reader")
    if args.native:
        reader,spec = restore(args.native,base["revision"],file_id(args.resolver))
        smoothing = {}
        if args.codebook:
            from .manifold import mount
            reader,smoothing = mount(reader,args.codebook,args.resolver)
        ids = torch.tensor(choice_ids(pipe.tokenizer,WORDS))
        reset(model)
        text = language(reader,net,pipe,context,queries,ids,args.batch)
        responses.update(text)
        details = dict(native=file_id(args.native),tokens=ids.tolist(),interface=file_id(native.__file__),**smoothing,
                       read_control="cut and zero LM pass shared within identical questions; separate feedback")
    elapsed = time.perf_counter()
    save_file(responses,str(args.output))
    return dict(program=file_id(__file__),base=base,resolver=file_id(args.resolver),basis=memory_id(net.memory),
                memory=file_id(args.memory),questions=file_id(args.later),outputs=file_id(args.output),
                elapsed=[round(t0-begin,4),round(then-t0,4),round(elapsed-then,4)],batch=args.batch,
                distinct=len(distinct),requests=6*len(queries),resources=resources(),**details)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("resolver",type=Path)
    cli.add_argument("memory",type=Path)
    cli.add_argument("later",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--codebook",type=Path)
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--threads",type=int,default=3)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
