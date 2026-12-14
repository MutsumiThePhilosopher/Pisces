"""Full two-segment gradient audit on an unmodified offline Qwen3.5 backbone."""
from dataclasses import asdict
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .backbone import choice_ids, file_id, load, reset, resources
from .bridge import Bridge, Layout, Passage


def rms(x):
    if x is None or not torch.isfinite(x).all():
        raise ValueError("missing or nonfinite gradient")
    return float(x.detach().float().square().mean().sqrt())


def run(folder,threads=3,seed=52433,checkpoint=False):
    torch.manual_seed(seed)
    proc,model,record = load(folder,threads=threads)
    reset(model)
    pipe = Passage(model,proc.tokenizer)
    shape = Layout(record["width"],scale=pipe.scale)
    bridge = Bridge(shape)
    docs = ["读书会原定周三，后来负责人确认改为周五。"]
    questions = ["读书会最新定在星期几？请回答一个字。"]
    answer = choice_ids(proc.tokenizer,("三","五"))
    if checkpoint:
        # Only the frozen language layers need re-computation, with dropout off.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        pipe.language.train()
    start = time.perf_counter()
    prev = bridge.initial(1)
    first = pipe.write(bridge,prev,docs)
    middle = time.perf_counter()
    reset(model)
    second = pipe.question(bridge,first.submitted,questions)
    out = pipe.choices(bridge,second,[["周三","周五"]])
    loss = F.cross_entropy(out.logits,torch.tensor([answer[1]]))
    tracked = {"first_write_hidden":first.write_hidden, "submitted":first.submitted,
               "read_again":second.read_embeddings,"lm_context":second.answer_hidden}
    for x in tracked.values():
        x.retain_grad()
    forward = time.perf_counter()
    # Only the second pass's full-vocabulary loss, no local auxiliary signal.
    loss.backward()
    end = time.perf_counter()
    gradients = {k:rms(x.grad) for k,x in tracked.items()}
    gradients.update(projection=rms(bridge.compress[1].weight.grad),gating=rms(bridge.gate.weight.grad),
                     reader=rms(bridge.expand[1].weight.grad),query_shared=rms(bridge.queries.grad))
    if any(x==0 for x in gradients.values()) or any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("broken gradient contract")
    return dict(backend=record, layout=asdict(shape), resources=resources(),seed=seed,
                forward_seconds=[round(middle-start,4),round(forward-middle,4)],
                backward_seconds=round(end-forward,4),loss=float(loss.detach()),gradients=gradients,
                interface_parameters=sum(p.numel() for p in bridge.parameters()),
                carry_bytes=first.submitted.nelement()*first.submitted.element_size(),
                source={p:file_id(Path(__file__).with_name(p)) for p in ("wiring.py","bridge.py","backbone.py")},
                cross_segment="differentiable tensor only",token_counts=[
                    int(pipe.tokens([pipe.prefix]).numel()+shape.read+pipe.tokens(docs).numel()+shape.write),
                    int(pipe.tokens([pipe.prefix]).numel()+shape.read+pipe.tokens(questions).numel()+shape.write+
                        pipe.tokens([pipe.suffix+"星期"]).numel())], activation_checkpoint=checkpoint,
                backbone_gradients=0,updates=0,native_cache=False,task="gradient connectivity only")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--checkpoint",action="store_true")
    parser.add_argument("--threads",type=int,default=3)
    opts = parser.parse_args()
    print(json.dumps(run(opts.folder,threads=opts.threads,checkpoint=opts.checkpoint),indent=2,allow_nan=False))
