"""Verify the real decoder path, including free generation, on a held episode.

This job has no controller, input device or tool dispatcher. Outputs belong
only to the private retrospective branch. Do not print their content.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save

from . import activities as a,backbone,consolidate,episode_code,neural_view,neural_worker
from .actual_trace import Trace
from .conjecture import canonical,digest
from .frozen_tail import Tail
from .memory_session import Generation,Stream
from .state_link import coupled


def initialize(trace_path,bank_path,checkpoint):
    link,meta = consolidate.restore(checkpoint)
    trace = Trace.read(trace_path)
    bank = episode_code.Bank.read(bank_path)
    if hasattr(link.c,"episode_size"):
        from .grounded_link import TimedView
        from .source_link import ReferencedView
        make = ReferencedView if link.c.recent==1 else TimedView
    else:
        from .episode_pairs import TrainingView
        make = TrainingView
    data = make(trace,bank)
    if meta["prefix"]!=data.prefix(meta["examples"]) or data.layout!=link.c:
        raise ValueError("different training ancestry")
    version = sha256(checkpoint.read_bytes()).hexdigest()
    return trace,data,link,meta,version


def query(e):
    x = e["value"]
    if e["source"]==a.REPORT:
        return "我想核对这段操作记忆。我当时请求了什么？实际收到了怎样的结果？只用一两句，记不清可以说不确定。"
    if e["source"] not in (a.INNER,a.ACTOR):
        raise ValueError("use an actual statement or receipt")
    question = x["request"].get("question")
    if not question:
        raise ValueError("the original statement has no question")
    return "我想重新考虑当时留下的这个疑问。根据自己的记忆用一两句作答，不清楚可说不确定。问题是："+a.clean(question)


@torch.inference_mode()
def check_path(model,processor,link,view,event):
    """Validate post-attention injection against the frozen suffix on real tokens."""
    tail = Tail.from_model(model)
    language = model.model.language_model
    passage = episode_code.passage(processor.tokenizer,event["source"],episode_code.select(event))
    if not passage.offsets:
        raise ValueError("no field to reconstruct")
    offset = passage.offsets[0]
    prefix = torch.tensor([passage.ids[:offset]],device=model.device)
    raw = []
    hook = language.layers[-1].post_attention_layernorm.register_forward_pre_hook(
        lambda _,args:raw.append(args[0].clone()))
    try:
        plain = language(input_ids=prefix,use_cache=False).last_hidden_state
        with coupled(language,link,view.numeric):
            joint = language(input_ids=prefix,use_cache=False).last_hidden_state
    finally:
        hook.remove()
    if len(raw)!=2 or not torch.equal(*raw):
        raise ValueError("coupling leaked upstream of its attachment")
    base = tail.hidden(raw[0],raw[0])
    replay = tail.hidden(raw[0],link.read(raw[0],view.numeric))
    torch.testing.assert_close(plain,base,rtol=0.,atol=0.)
    torch.testing.assert_close(joint,replay,rtol=0.,atol=0.)
    label = passage.ids[offset]
    y = torch.tensor([label,label],device=model.device)
    logits = tail.logits(torch.cat((plain,joint))[:,-1])
    truth = torch.nn.functional.cross_entropy(logits,y,reduction="none")
    return dict(verified=True,tokens=offset,delta_rms=float((plain.float()-joint.float()).square().mean().sqrt()),
                base_nll=float(truth[0]),linked_nll=float(truth[1]),
                correct=(logits.argmax(1)==y).tolist())


@torch.inference_mode()
def deliberate(worker,link,view,prompt,limit,*,plain=False):
    vision = worker.vision
    episode = Generation(vision.model,link,view) if not plain else None
    with (episode.session() if episode else nullcontext()):
        # Paired offline reads share randomness as well as the prompt.
        result = worker.plan(dict(prompt=prompt,read=[],limit=limit,seed=int(digest(prompt)[:12],16)))
    proposal = None
    if episode and not result["truncated"] and result["tokens"][1]>1:
        proposal = episode.finish(result,vision.revision)
        proposal.check(digest(prompt),digest(result["answer"]),vision.revision,view.seal)
    return result,proposal


def store_output(path,view,reply,candidate,model,seq):
    if path.exists() or path.parent.stat().st_mode&0o077:
        raise PermissionError("fresh private output required")
    doc = dict(source=seq,model=model,basis=view.seal if view else None,
               response=reply,proposal=candidate.seal if candidate else None,
               status="uncommitted",effects=0)
    tensors = {"report":torch.frombuffer(bytearray(canonical(doc).encode()),dtype=torch.uint8)}
    if candidate:
        tensors["activation"] = candidate.content
    with path.open("xb") as out:
        out.write(save(tensors))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("trace",type=Path)
    p.add_argument("features",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--events",type=int,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--limit",type=int,default=80)
    p.add_argument("--modes",default="plain,after")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("separate the drafts")
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    trace,data,link,meta,version = initialize(args.trace,args.features,args.checkpoint)
    selected = {e["seq"]:e for e in trace.events if e["seq"] in args.events}
    rows = [data.index[selected[i]["uid"]] for i in args.events]
    if min(rows)<meta["examples"]:
        raise ValueError("choose a record after training")
    stream = Stream.replay(link,version,data,max(rows)+1)
    with torch.no_grad():
        batch = data.current(link,end=max(rows)+1)
        for row in rows:
            view = stream.read(data.bindings[row].uid)
            reference = batch.bank(torch.tensor([row]),link.c.recent)
            torch.testing.assert_close(view.numeric,reference,atol=.001,rtol=.001)
            torch.testing.assert_close(view.forecast[0],batch.forecast[row],atol=.001,rtol=.001)
    processor,model,info = backbone.load(args.model,threads=args.threads)
    if info["revision"]!=meta["language"] or info["trainable"]:
        raise ValueError("wrong backbone")
    agent = neural_worker.Worker(args.model)
    agent.vision = neural_view.Vision(processor,model,info["revision"])
    args.output.mkdir(mode=0o700)
    print(canonical(dict(stage="mounted",count=len(stream.keys),trainable=info["trainable"],
                         seconds=round(time.monotonic()-start,3))),flush=True)
    for i in args.events:
        event = selected[i]
        view = stream.read(event["uid"])
        validation = check_path(model,processor,link,view,event)
        print(canonical(dict(index=i,path=validation)),flush=True)
        prompt = query(event)
        for mode in filter(None,args.modes.split(",")):
            if mode not in ("plain","before","after"):
                raise ValueError("unknown stage")
            bound = stream.read(event["uid"],before=mode=="before")
            reply,pending = deliberate(agent,link,bound,prompt,args.limit,plain=mode=="plain")
            store_output(args.output/(str(i)+"-"+mode+".safetensors"),
                         bound if mode!="plain" else None,reply,pending,info["revision"],i)
            print(canonical(dict(index=i,mode=mode,proposal=bool(pending),
                                 tokens=reply["tokens"],truncated=reply["truncated"],
                                 seconds=round(reply["generation_s"],2),
                                 effects=0)),flush=True)


if __name__=="__main__":
    main()
