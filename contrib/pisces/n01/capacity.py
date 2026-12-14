"""Measure an offline semantic loop on an actual device, without any private examples.

The backbone is real. The low-rank basis and activity adapter here start
from a random seed. The experiment measures resources and gradient paths,
not task accuracy, trained checkpoint performance or continuous deployment.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time

import torch
from torch.nn import functional as F

from .backbone import choice_ids,file_id,load,prompt,reset,resources
from .bridge import Passage
from .native import Interface,NativeSpec,checkpoint
from .semantic import Survey
from .slate import Spec,Resolver


class Meter:
    """Device-wide power at sampled instants. No process-energy attribution."""
    def __init__(self,device):
        self.cuda = torch.device(device).type=="cuda"
        self.samples = []
        self.halt = threading.Event()

    def monitor(self):
        while not self.halt.is_set():
            try:
                cmd = ["nvidia-smi","-i","0","--query-gpu=power.draw,memory.used","--format=csv,noheader,nounits"]
                power,used = map(float,subprocess.check_output(cmd,timeout=3,stderr=subprocess.DEVNULL).decode().split(","))
                if math.isfinite(power) and math.isfinite(used) and power>0:
                    self.samples.append((time.monotonic(),power,used))
            except (OSError,subprocess.SubprocessError,ValueError):
                return
            self.halt.wait(.25)

    def __enter__(self):
        if self.cuda:
            self.thread = threading.Thread(target=self.monitor,daemon=True)
            self.thread.start()
        return self

    def __exit__(self,*args):
        if self.cuda:
            self.halt.set()
            self.thread.join(timeout=4)

    def mark(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.monotonic()

    def measure(self,name,fn):
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start = self.mark()
        try:
            result = dict(status="ok",**fn())
        except torch.cuda.OutOfMemoryError:
            result = dict(status="oom")
        end = self.mark()
        samples = [(w,m) for t,w,m in self.samples if start<=t<=end]
        if self.cuda:
            result.update(allocated_bytes=torch.cuda.max_memory_allocated(),
                          reserved_bytes=torch.cuda.max_memory_reserved())
        return dict(stage=name,seconds=round(end-start,5),samples=len(samples),
                    mean_w=statistics.mean(x[0] for x in samples) if samples else None,
                    peak_w=max((x[0] for x in samples),default=None),
                    device_peak_mib=max((x[1] for x in samples),default=None),**result)


def finite_norm(x):
    if x is None:
        raise ValueError("disconnected")
    val = float(x.detach().float().norm())
    if not 0<val<math.inf:
        raise ValueError("zero or nonfinite gradient")
    return val


def picture():
    from PIL import Image,ImageDraw
    image = Image.new("RGB",(448,280),"white")
    pen = ImageDraw.Draw(image)
    pen.rectangle((12,10,210,260),fill="blue")
    pen.rectangle((225,10,430,260),fill="orange")
    return image


@torch.no_grad()
def plain(processor,model,device,visual=False):
    reset(model)
    line = "左侧是什么颜色？" if visual else "周五的前一天是周几？"
    data = prompt(processor,line,picture() if visual else None).to(device)
    result = model(**data,use_cache=False,logits_to_keep=1)
    if result.past_key_values is not None or not torch.isfinite(result.logits).all():
        raise RuntimeError("unexpected model output")
    reset(model)
    return dict(tokens=int(data.input_ids.numel()),vision=visual,
                pixel_shape=list(data.pixel_values.shape) if visual else None)


def construct(pipe,width):
    # A random orthogonal scale approximation for the resource trial.
    model = Resolver(Spec(width)).eval().requires_grad_(False)
    with torch.no_grad():
        model.memory.project.basis.normal_(std=(width*4)**-.5)
    reader = Interface(NativeSpec(width,model.c.hidden,pipe.scale))
    survey = Survey(width,pipe.scale)
    return tuple(unit.to(pipe.device) for unit in (model,reader,survey))


def loop(pipe,units,target,n,turns,depth,optimizer=None,clean=lambda:None):
    """Read one or two earlier Chinese notices, decide later, optionally train.

    depth=0 measures inference. For depth=1, only the later native reader
    is differentiable. At depth=2 the original observations are also live.
    """
    if depth not in (0,1,2) or n<=0 or turns not in (1,2) or (depth==0)!=(optimizer is None):
        raise ValueError("unsupported schedule")
    resolver,reader,collector = units
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    data = ["读书小组最早通知的时间是周三。","主办方刚发了更正，读书小组现在定在周五。"]
    ask = ["按最新通知，读书小组是周几？"]*n
    state = resolver.memory.empty(n)
    with torch.set_grad_enabled(depth==2):
        for sentence in data[-turns:]:
            clean()
            value = collector(pipe,[sentence]*n)
            state = resolver.memory.observe(state,value,value.new_ones(n))
    with torch.no_grad():
        clean()
        q = resolver.memory.project(collector(pipe,ask),True)
    with torch.set_grad_enabled(depth==2):
        z = resolver(state,q[:,None]).context[:,0]
    clean()
    with torch.set_grad_enabled(depth>0):
        outcome = reader(resolver,pipe,z,ask)
        label = torch.full((n,),target,dtype=torch.long,device=state.device)
        policy = torch.full((n,),4,dtype=torch.long,device=state.device)
        fact = F.one_hot(policy,7).float()
        loss = (F.cross_entropy(outcome.logits,label)+F.cross_entropy(outcome.policy,policy)
                +F.binary_cross_entropy_with_logits(outcome.prediction,fact))
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    norms = {}
    if optimizer:
        loss.backward()
        norms["read"] = finite_norm(reader.up[1].weight.grad)
        norms["feedback"] = finite_norm(reader.down[1].weight.grad)
        if depth==2:
            norms["earlier_write"] = finite_norm(collector.write.grad)
        elif collector.write.grad is not None:
            raise ValueError("unintended prior gradient")
        if any(v.grad is not None for unit in (resolver,pipe.language,pipe.head) for v in unit.parameters()):
            raise ValueError("base changed")
        optimizer.step()
    return dict(batch=n,turns=turns,depth=depth,loss=float(loss.detach()),norms=norms,
                state_bytes=state.numel()*state.element_size(),updated=optimizer is not None)


def run(folder,device="cuda",threads=2,seed=732461):
    torch.manual_seed(seed)
    met = Meter(device)
    if met.cuda and (torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()):
        raise ValueError("expected one BF16 device")
    records = []
    def measurement(name,fn):
        output = met.measure(name,fn)
        records.append(output)
        print(json.dumps(output,allow_nan=False),flush=True)
        return output["status"]=="ok"
    with met:
        proc,model,base = load(folder,device=device,threads=threads)
        pipe = Passage(model,proc.tokenizer)
        if met.cuda:
            base.update(gpu=torch.cuda.get_device_name(0),total_bytes=torch.cuda.get_device_properties(0).total_memory,
                        cuda=torch.version.cuda)
        print(json.dumps(dict(stage="backbone",base=base)),flush=True)
        measurement("cold_text",lambda:plain(proc,model,device))
        measurement("warm_text",lambda:plain(proc,model,device))
        measurement("vision",lambda:plain(proc,model,device,True))
        units = construct(pipe,base["width"])
        target = choice_ids(pipe.tokenizer,("周五",))[0]
        def exercise(n,turns,depth,opt=None):
            return loop(pipe,units,target,n,turns,depth,opt,lambda:reset(model))
        for n in (1,4,12):
            if not measurement("inference_"+str(n),lambda:exercise(n,2,0)):
                break
        checkpoint(model,pipe)
        trained = list(units[1].parameters())+list(units[2].parameters())
        opt = torch.optim.AdamW(trained,lr=1.e-4)
        for depth,n,turns in [(1,1,1),(2,1,1),(2,1,2),(2,4,2),(2,4,2)]:
            if not measurement(f"gradient_{depth}_{n}_{turns}",lambda:exercise(n,turns,depth,opt)):
                break
    return dict(program=file_id(__file__),seed=seed,base=base,stages=records,
                parameters=sum(p.numel() for p in trained),resources=resources(),
                note="Synthetic repeated inputs. Random adapter and projection. Sampled GPU-wide watts, no energy bill.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--threads",type=int,default=2)
    args = cli.parse_args()
    print(json.dumps(dict(stage="complete",result=run(args.folder,args.device,args.threads)),allow_nan=False))
