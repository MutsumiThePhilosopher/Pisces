"""Chronological, single-owner writer -> reader -> Qwen consolidation.

All supervised targets are complete, verified fields. Training consumes only
data, never a tool, shell or live control connection. No decoder caches.
"""
import argparse
from collections import Counter, OrderedDict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from safetensors.torch import load_file,save_file
import torch

from . import backbone,middle as m,middle_forward as path
from .conjecture import canonical,digest
from .learning_material import prompt


def seal(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def emit(path,value,mode="x"):
    with path.open(mode) as f:
        f.write(canonical(value)+"\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(path.read_bytes())


def rows(path,identity):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    if digest(data)!=identity or len({x["id"] for x in data})!=len(data):
        raise ValueError("unapproved examples or duplicate IDs")
    for x in data:
        if (x["answer"] not in x["answers"] or not x["proof"] or
                x["split"] not in ("train","dev","test") or
                not x["records"] or max(z["at"] for z in x["records"])>=x["when"]):
            raise ValueError("illegal target or prefix")
        if "local" in x and not (x["proof"]["state_seq"]<x["proof"]["question_seq"]
                    <x["proof"]["target_seq"] and x["proof"]["supervised"]):
            raise ValueError("unsettled or future observation")
    return data


def encoder_identity(root,info):
    return digest(dict(id=info["revision"],parameters=info["expected_sha256"],
            numerical=[info[k] for k in ("dtype","device","torch","transformers","processor")],
            processor={n:seal(root/n) for n in ("tokenizer.json","tokenizer_config.json",
                    "chat_template.jinja","config.json","preprocessor_config.json")},
            boundary=m.VERSION,implementation=[seal(Path(z.__file__)) for z in (m,path)]))


class Engine:
    """One Qwen owner. Frozen encodings are keyed by actual causal inputs."""
    def __init__(self,language,options):
        before = time.monotonic()
        processor,self.model,self.info = backbone.load(language,threads=options["threads"])
        self.tok = processor.tokenizer
        self.origin = m.validate_backbone(self.model).weight
        self.identity = encoder_identity(language,self.info)
        if (m.fingerprint(self.origin)!=options["original"] or
                self.info["revision"]!=options["backbone"] or self.info["device"]!="cpu"):
            raise ValueError("wrong frozen backbone")
        self.base_id = options["original"]
        self.encodings = {}
        self.prefixes = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0
        self.reader = m.Middle()
        self.master = None
        self.info.update(switch_s=time.monotonic()-before,encoder=self.identity,
                      cpu=os.uname().machine,cuda=torch.cuda.is_available())
        if self.info["switch_s"]>options["service_switch_s"]:
            raise TimeoutError("service switch")

    def get(self,row,full,target):
        tokens,start,y = path.question(self.tok,prompt(row,full),target)
        key = path.signature(self.identity,tokens,start,(row["id"],row["when"]))
        if key not in self.prefixes:
            part = path.prefix(self.model,torch.tensor([tokens]))
            n = sum(t.numel()*t.element_size() for t in (part.h,part.pos,*part.rotary,part.mask,
                            part.linear) if t is not None)
            self.prefixes[key] = (part,n)
            self.bytes += n
            self.misses += 1
            while self.bytes>384*1024**2 and len(self.prefixes)>1:
                self.bytes -= self.prefixes.popitem(last=False)[1][1]
        else:
            self.hits += 1
            self.prefixes.move_to_end(key)
        return self.prefixes[key][0],start,y,key

    def bank(self,row):
        records = row["records"]
        inputs,proof = m.encode_items(self.model,self.tok,records,self.encodings,self.identity)
        features = torch.tensor([[m.features(z,row["when"]) for z in records]])
        local = torch.tensor([row["local"]]) if "local" in row else None
        return self.reader.writer(inputs[None],features,state=local),proof

    def trainable(self):
        params = dict(self.reader.named_parameters())
        if self.master is not None:
            params["qwen.16."+m.MATRIX] = self.master
        return params

    def optimizer(self,settings):
        named = self.trainable()
        rest = [v for k,v in named.items() if not k.startswith("qwen.") and k!="gate"]
        groups = [dict(params=rest,lr=settings["projection_lr"]),
                  dict(params=[named["gate"]],lr=settings["gate_lr"],weight_decay=0.)]
        if self.master is not None:
            groups.append(dict(params=[self.master],lr=settings["matrix_lr"],weight_decay=0.))
        return torch.optim.AdamW(groups,betas=(.9,.98),eps=1.e-8,weight_decay=.005,foreach=False)

    def save(self,root,opt):
        params,stats = {},{}
        for key,x in self.trainable().items():
            if not torch.isfinite(x).all():
                raise ArithmeticError("nonfinite candidate")
            if x is self.master:
                params["service"] = x.detach().bfloat16()
                stats["master"] = x.detach()
            else:
                params["reader."+key] = x.detach()
            for k,v in opt.state[x].items():
                if not torch.isfinite(v).all():
                    raise ArithmeticError("nonfinite moments")
                stats[key+"."+k] = v
        save_file(params,root/"inference.safetensors")
        save_file(stats,root/"optimizer.safetensors")
        service = params.get("service",self.origin)
        return dict(inference=seal(root/"inference.safetensors"),optimizer=seal(root/"optimizer.safetensors"),
                matrix=m.fingerprint(service),changed=int((self.origin!=service).sum().item()),
                rms=float((self.origin.float()-service.float()).square().mean().sqrt()),
                gate=float(self.reader.gate.detach()),master=self.master is not None,
                optimizer_step={k:int(opt.state[v]["step"]) if opt.state[v] else 0
                                     for k,v in self.trainable().items()})

    def restore(self,root,expected=None,*,resume=False):
        meta = read(root/"manifest.json")
        if ((expected and digest(meta)!=expected) or meta["interface"]!=m.VERSION or
                meta["model"]["encoder"]!=self.identity or meta["original"]!=self.base_id):
            raise ValueError("incompatible generation")
        path = root/"inference.safetensors"
        if path.is_symlink() or seal(path)!=meta["inference"]:
            raise ValueError("inference digest")
        params = load_file(path)
        service = params.pop("service",None)
        if ((service is not None)!=meta["master"] or
                 m.fingerprint(service if service is not None else self.origin)!=meta["matrix"]):
            raise ValueError("matrix identity")
        self.reader.load_state_dict({k.removeprefix("reader."):v for k,v in params.items()})
        self.master = service
        if resume:
            path = root/"optimizer.safetensors"
            if path.is_symlink() or seal(path)!=meta["optimizer"]:
                raise ValueError("optimizer digest")
            stats = load_file(path)
            if service is not None:
                saved = stats.pop("master")
                if not torch.equal(saved.bfloat16(),service):
                    raise ValueError("master mismatch")
                self.master = torch.nn.Parameter(saved)
            return stats
        return meta

    def moments(self,opt,stats):
        for name,x in self.trainable().items():
            if name+".step" not in stats:
                continue
            d = {k:stats.pop(name+"."+k) for k in ("step","exp_avg","exp_avg_sq")}
            if any(d[k].shape!=x.shape for k in ("exp_avg","exp_avg_sq")):
                raise ValueError("incompatible optimizer geometry")
            opt.state[x] = d
        if stats:
            raise ValueError("unexpected optimizer state")


def curriculum(public,personal,settings,rng):
    def passes(dataset):
        candidates = [x for x in dataset if x["split"]=="train"]
        if not candidates:
            raise ValueError("missing train split")
        while True:
            rng.shuffle(candidates)
            yield from candidates
    shared = passes(public)
    local = passes(personal)
    while True:
        task = next(shared if not personal or rng.random()<settings["past"] else local)
        yield task,rng.random()<settings["full"]


def grad_norms(e):
    def norm(x):
        return float(x.grad.norm()) if x is not None and x.grad is not None else 0.
    r = e.reader
    return dict(gate=norm(r.gate),reader=norm(r.o.weight),query=norm(r.q.weight),
                writer=norm(r.writer.write.weight),context=norm(r.writer.context.weight),
                temporal=norm(r.writer.temporal.weight_ih),local=norm(r.writer.local.weight),
                matrix=norm(e.master))


def charges(output):
    steps,tokens,wall = 0,0,0.
    for log in output.glob("*/steps.jsonl"):
        last = 0.
        for line in log.read_bytes().splitlines():
            entry = json.loads(line)
            steps += 1
            tokens += entry["tokens"]
            last = entry["elapsed_s"]
        wall += last
    return steps,tokens,wall


@contextmanager
def owner(directory):
    if directory.is_symlink() or directory.stat().st_mode&0o077:
        raise PermissionError("private training directory required")
    with (directory/".exclusive").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def train(args):
    started = time.monotonic()
    budget = read(args.budget)
    step0,tokens0,wall0 = charges(args.out)
    label = args.stage
    settings = budget["stages"][label]
    root = args.out/label
    if step0+settings["steps"]>budget["max_steps"]:
        raise ValueError("step cap")
    if label=="correction" and not args.diagnosis:
        raise ValueError("must supply a specific correction")
    prior = None
    if args.parent:
        prior = read(args.parent/"manifest.json")
        if digest(prior)!=args.parent_id:
            raise ValueError("unexpected parent")
    public = rows(args.public,budget["public"])
    local = []
    private = {}
    if args.personal:
        private = read(args.personal/"lineage.json")
        local = rows(args.personal/"personal.jsonl",private["seal"])
    if label!="public":
        if not prior or not args.admission:
            raise ValueError("previous stage not reviewed")
        gate = read(args.admission)
        if (gate["parent"]!=digest(prior) or gate["next"]!=label or not gate["admit"]
                or gate["personal"]!=digest(private)):
            raise ValueError("missing or incompatible admission")
        if not local:
            raise ValueError("private cohort missing")
        if label=="correction":
            note = read(args.diagnosis)
            if (prior["stage"]!="joint" or not prior["master"] or
                    note["budget"]!=seal(args.budget) or note["parent"]!=digest(prior) or
                    note["recipe"]!="full-personal-text-only"):
                raise ValueError("unbound correction")
    elif prior or local:
        raise ValueError("public pretraining must be separate")
    root.mkdir(mode=0o700)
    seed = budget["seed"]
    torch.manual_seed(seed)
    engine = Engine(args.language,budget)
    previous = engine.restore(args.parent,args.parent_id,resume=True) if prior else {}
    if label=="joint" and engine.master is None:
        engine.master = torch.nn.Parameter(engine.origin.detach().float().clone())
    opt = engine.optimizer(settings)
    engine.moments(opt,previous)
    initial = {k:m.fingerprint(v) for k,v in engine.trainable().items()}
    rng = random.Random(str(seed)+label)
    plan = curriculum(public,local,settings,rng)
    startinfo = dict(stage=label,settings=settings,parent=args.parent_id,budget=seal(args.budget),
           admission=seal(args.admission) if args.admission else None,
           diagnosis=seal(args.diagnosis) if args.diagnosis else None,
           model=engine.info,personal=digest(private) if local else None,public=budget["public"],
           interface=m.VERSION,original=budget["original"],trainer=seal(Path(__file__)),
           material=seal(Path(prompt.__code__.co_filename)),initial=initial,
           through=private.get("train_through"),seed=seed,
           optimizer_spec=[{k:v for k,v in g.items() if k!="params"} for g in opt.param_groups])
    emit(root/"start.json",startinfo)
    print(canonical(dict(event="start",**startinfo)),flush=True)
    total,taught = 0,0
    used,counts,max_grad = set(),Counter(),Counter()
    personal_ids = {row["id"] for row in local}
    for i in range(1,settings["steps"]+1):
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        examples = []
        charge = 0
        for j in range(budget["accumulate"]):
            row,full = next(plan)
            # Full personal prompts carry the entire proposal. Teach the
            # master on this path without relying on a saturated reader.
            closed = label=="correction" and full and row["id"] in personal_ids
            bank,proof = (None,[]) if closed else engine.bank(row)
            piece,start,y,key = engine.get(row,full,row["answer"])
            cost = len(y)+start+1+sum(e["processed"] for e in proof)
            charge += cost
            if (tokens0+total+charge>budget["training_tokens"] or
                    time.monotonic()-started+wall0>budget["training_wall_s"]):
                raise TimeoutError("budget exhausted")
            out = path.suffix(engine.model,engine.reader,bank,piece,master=engine.master)
            loss,right = path.loss(engine.model,out,start,y)
            (loss/budget["accumulate"]).backward()
            taught += len(y)
            entry = dict(row=row["id"],evidence=digest(row["proof"]),full=full,
                         loss=float(loss.detach()),supervised=len(y),correct=right,
                         prefix=key,bank=None if closed else digest(proof),shift=start,cost=cost)
            examples.append(entry)
            counts[row["kind"]+("/full" if full else "/limited")] += 1
            used.add(row["source"])
            del loss,out,bank
        gradients = grad_norms(engine)
        for k,v in gradients.items():
            max_grad[k] = max(v,max_grad[k])
        norm = torch.nn.utils.clip_grad_norm_(list(engine.trainable().values()),1.,
                                               error_if_nonfinite=True,foreach=False)
        opt.step()
        total += charge
        log = dict(step=i,elapsed_s=time.monotonic()-started,step_s=time.monotonic()-tic,
                   gradient=float(norm),norms=gradients,tokens=charge,cumulative=total,
                   samples=examples,gate=float(engine.reader.gate.detach()),
                   hit=engine.hits,miss=engine.misses,**backbone.resources())
        emit(root/"steps.jsonl",log,"a")
        if i<=2 or i%20==0 or i==settings["steps"]:
            print(canonical(log),flush=True)
    trained = engine.save(root,opt)
    final = {k:m.fingerprint(v) for k,v in engine.trainable().items()}
    elapsed = time.monotonic()-started
    disk = sum(f.stat().st_size for f in args.out.glob("*/*") if f.is_file())
    if (disk>budget["training_disk_bytes"] or elapsed+wall0>budget["training_wall_s"] or
            m.fingerprint(engine.origin)!=budget["original"]):
        raise ValueError("release limits or immutable origin changed")
    result = dict(**startinfo,**trained,**backbone.resources(),steps=i,tokens=total,
                 supervised=taught,counts=dict(counts),groups=len(used),final=final,
                 gradients=dict(max_grad),runtime_s=elapsed,gpu_s=0,usd=0,disk_bytes=disk,
                 log=seal(root/"steps.jsonl"))
    emit(root/"manifest.json",result)
    print(canonical(dict(event="end",stage=label,id=digest(result),**trained,
                        runtime_s=elapsed,tokens=total,supervised=taught)),flush=True)


def main(argv):
    a = argparse.ArgumentParser()
    for arg in ("language","budget","public","out"):
        a.add_argument(arg,type=Path)
    a.add_argument("stage",choices=("public","personal","joint","correction"))
    for arg in ("parent","admission","personal"):
        a.add_argument("--"+arg,type=Path)
    a.add_argument("--parent-id")
    a.add_argument("--diagnosis",type=Path)
    args = a.parse_args(argv)
    with owner(args.out):
        train(args)
