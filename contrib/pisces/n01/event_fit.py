"""Fit a readout, conditional page prediction and policy on frozen per-notice features."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from .backbone import file_id,resources
from .encounters import pool
from .event_data import evaluation,pack,training
from .event_score import Outcome,score
from .semantic import read_file
from .slate import Resolver,Spec
from .relative import Relative


def programs():
    return {file:file_id(Path(__file__).with_name(file)) for file in (
        "semantic.py","event_data.py","slate.py","encounters.py","event_fit.py","event_score.py","relative.py")}


def make_model(architecture,spec):
    return {"absolute":Resolver,"relative":Relative}[architecture](spec)


def load_model(path,revision):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["setup"])
    if meta["model"]!=revision or meta["sources"]["slate.py"]!=file_id(Path(__file__).with_name("slate.py")):
        raise ValueError("different backend or neural model")
    spec = Spec(**{**meta["spec"],"channels":tuple(meta["spec"]["channels"])})
    architecture = meta.get("architecture","absolute")
    if architecture=="relative" and meta["sources"]["relative.py"]!=file_id(Path(__file__).with_name("relative.py")):
        raise ValueError("incompatible timing model")
    resolver = make_model(architecture,spec)
    resolver.load_state_dict(load_file(str(path)),strict=True)
    resolver.eval().requires_grad_(False)
    return resolver,meta


def projected(model,data):
    return model.memory.project(data.rows),model.memory.project(data.rows,True)


def losses(raw,data):
    # No gradient flows from future questions into past inputs in the
    # precomputed arm. The resolver is shared by all questions and episodes.
    language = F.cross_entropy(raw.word.flatten(0,1),data.target.flatten())
    pred = F.binary_cross_entropy_with_logits(raw.forecast,data.pages.float(),
                                              pos_weight=raw.forecast.new_tensor(4.))
    policy = F.cross_entropy(raw.policy.flatten(0,1),data.target.flatten())
    source = F.cross_entropy(raw.scores.flatten(0,1),data.source.flatten())
    return torch.stack((language,pred,policy,source))


@torch.no_grad()
def evaluate(net,features,split,seed,count,controls=True):
    design = list(evaluation(split,seed,count))
    validation = pack(design,features.index,net.c.slots)
    state,query = validation.inputs(*projected(net,features),net.memory)
    net.eval()
    scores = {}
    def record(name,memory,queries,**args):
        measured = Outcome.from_network(net(memory,queries,**args))
        scores[name] = score(design,measured,capacity=net.c.slots)
    record("ordinary",state,query)
    if controls:
        record("clear",torch.zeros_like(state),query)
        record("cut_similarity",state,query,similarity=False)
        record("cut_time",state,query,time=False)
        if isinstance(net,Relative):
            record("cut_gaps",state,query,gaps=False)
            record("cut_order",state,query,order=False)
        record("swap_history",state.unflatten(0,(-1,2)).flip(1).flatten(0,1),query)
        record("swap_group_question",state,query.roll(3,1))
        record("swap_version_question",state,query[:,[1,0,2,4,3,5]])
    return scores


def run(args):
    if args.output.exists():
        raise FileExistsError("keep preceding checkpoint")
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train = read_file(args.train,"fit")
    dev = read_file(args.dev,"dev")
    if train.revision!=dev.revision:
        raise ValueError("the two batches must use the same feature encoder")
    design_fn = training
    additions = {}
    base_size = len(train.rows)
    if not args.lessons and (args.initial_basis or args.only_calibrate):
        raise ValueError("basis controls require the supplementary question set")
    if args.initial_basis and args.only_calibrate:
        raise ValueError("these controls cancel out")
    if args.lessons is not None:
        from . import lessons
        before = len(train.rows)
        train = lessons.attach(args.lessons,train)
        if not args.only_calibrate:
            design_fn = lessons.sampled
        additions = dict(lesson_source=file_id(lessons.__file__),lesson_data=file_id(args.lessons),
                         additional_training_questions=len(train.rows)-before)
    channels = {"all":(0,1,2,3),"write":(2,3),"obs":(0,1),"words":(0,)}[args.channels]
    c = Spec(width=train.rows.size(-1),channels=channels,rank=args.rank)
    net = make_model(args.architecture,c)
    memory = net.memory
    n = len(pool("fit")[0])
    calibration_end = base_size if args.initial_basis else len(train.rows)
    memory.project.calibrate(train.rows[:n],train.rows[n:calibration_end])
    signals = projected(net,train)
    design = pack(design_fn(args.history_seed,args.histories),train.index,c.slots)
    meta = dict(model=train.revision,spec=asdict(c),sources=programs(),seed=args.seed,
                architecture=args.architecture,basis_questions=calibration_end-n,
                lesson_training=bool(args.lessons and not args.only_calibrate),
                histories=args.histories,history_seed=args.history_seed,steps=args.steps,
                parameters=sum(t.numel() for t in net.parameters() if t.requires_grad),
                slots=c.slots,state_bytes=c.bytes,regime=args.channels,fit_sha256=file_id(args.train),
                dev_sha256=file_id(args.dev),source_weight=args.source,rate=args.lr,batch=args.batch,
                optimizer="AdamW + cosine",target="8-class head, 7 page forecasts, 8 actions, optional source loss",
                score_seed=19081,dev_pairs=96,exemplar_lookup=False,**additions)
    opt = torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=args.lr*.1)
    weights = torch.tensor([1.,1.,1.,args.source])
    blocks = []
    begin = time.perf_counter()
    for i in range(1,args.steps+1):
        rows = design.subset(torch.randint(0,args.histories,(args.batch,)))
        state,q = rows.inputs(*signals,memory)
        opt.zero_grad(set_to_none=True)
        raw = net(state,q)
        parts = losses(raw,rows)
        loss = parts@weights
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i in (1,10,args.steps) or i%100==0:
            report = dict(step=i,parts=[round(float(x),5) for x in parts.detach()],
                          answer=float((raw.word.argmax(-1)==rows.target).float().mean()),
                          source=float((raw.scores.argmax(-1)==rows.source).float().mean()),
                          gradient=round(float(gradient),4),seconds=round(time.perf_counter()-begin,3))
            blocks.append(report)
            print(i,report["parts"],round(report["answer"],3),round(report["source"],3),report["seconds"],
                  file=sys.stderr,flush=True)
    save_file(net.state_dict(),str(args.output),metadata={"setup":json.dumps(meta)})
    restored,_ = load_model(args.output,dev.revision)
    results = evaluate(restored,dev,"dev",meta["score_seed"],meta["dev_pairs"])
    return dict(metadata=meta,blocks=blocks,development=results,resources=resources(),
                checkpoint=file_id(args.output),checkpoint_size=args.output.stat().st_size,
                seconds=round(time.perf_counter()-start,3))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("train",type=Path)
    cli.add_argument("dev",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--lessons",type=Path)
    cli.add_argument("--architecture",choices=("absolute","relative"),default="absolute")
    cli.add_argument("--initial-basis",action="store_true")
    cli.add_argument("--only-calibrate",action="store_true")
    cli.add_argument("--source",type=float,default=1.)
    cli.add_argument("--channels",choices=("all","write","obs","words"),default="all")
    cli.add_argument("--rank",type=int,default=128)
    cli.add_argument("--seed",type=int,default=1151)
    cli.add_argument("--history-seed",type=int,default=52171)
    cli.add_argument("--histories",type=int,default=4096)
    cli.add_argument("--steps",type=int,default=800)
    cli.add_argument("--lr",type=float,default=.002)
    cli.add_argument("--batch",type=int,default=32)
    cli.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
