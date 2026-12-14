"""A small supervised language curriculum, written by the assistant.

These are new training utterances, never a dispatch table. They are paired
with training histories. No phrase, parser or role key from this module is
imported by the inference model. All three roles are elicited with similar
word order so punctuation and question style alone are unhelpful.
"""
import argparse
import json
from pathlib import Path
from random import Random
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .encounters import IDENTITIES,PARTIES,Request
from .event_data import training
from .semantic import Features,Survey,batches,fingerprint
from . import semantic


TEACHING = (
    ("{group}最初说哪天办？","{group}目前说哪天办？","{friend}说{group}哪天办？"),
    ("{group}一开始公布的是星期几？","{group}最近公布的是星期几？","{friend}以为{group}是星期几？"),
    ("我要核对{group}头一次公布的日子。周几？","我要核对{group}刚公布的日子。周几？",
     "我要核对{friend}之前讲的{group}。周几？"),
    ("最早定下来的{group}时间是哪天？","到目前为止定下来的{group}时间是哪天？",
     "说起{group}，{friend}听到的是哪天？"),
    ("先不管以后的变动，{group}原定哪天？","不看旧消息，{group}如今定在哪天？",
     "先不管公告，按{friend}的理解{group}定在哪天？"),
    ("{group}最先发出来的公告写了星期几？","{group}最后发出来的公告写了星期几？",
     "{group}这件事，{friend}猜的是星期几？"),
    ("{group}第一条消息里的日期呢？","{group}最后一条官方消息里的日期呢？",
     "关于{group}，{friend}提到的日期呢？"),
    ("我想找{group}最初计划的那一天。","我想找{group}最终确认的那一天。","我想找{friend}说的{group}那一天。"),
    ("{group}开始时定在星期几来着？","{group}现阶段定在星期几来着？",
     "照{friend}讲的，{group}在星期几来着？"),
    ("最早那次通知，{group}写的何时？","新出的那次通知，{group}写的何时？",
     "上次聊天，{friend}说{group}何时？"),
    ("按{group}最初方案，我哪天出发？","按{group}现行方案，我哪天出发？",
     "按{friend}说的，我哪天去{group}？"),
    ("{group}一开始公布时，我该记哪天？","我现在要去{group}，得记哪天？",
     "只听{friend}的话，我会把{group}记成哪天？"),
)


def curriculum():
    result = {}
    for i,(group,name) in enumerate(zip(IDENTITIES["fit"],PARTIES["fit"],strict=True)):
        for j,triplet in enumerate(TEACHING):
            if (j+i)%2:
                continue
            for role,text in enumerate(triplet):
                q = Request(text.format(group=group,friend=name),i,role)
                result.setdefault((i,role),[]).append(q)
    return result


def sampled(seed,n):
    # Use the identical underlying histories, query order and target roles as the control.
    rng = Random(seed+2183)
    bank = curriculum()
    for history,rows in training(seed,n):
        yield history,[rng.choice(bank[v.group,v.role]) if rng.random()<.75 else v for v in rows]


def materials():
    return tuple(sorted(set(q.text for values in curriculum().values() for q in values)))


def attach(path,features):
    with safe_open(path,framework="pt") as f:
        m = json.loads(f.metadata()["config"])
    qs = materials()
    if (m["revision"]!=features.revision or m["source"]!=file_id(__file__)
            or m["extractor"]!=file_id(semantic.__file__) or m["fingerprint"]!=fingerprint(qs)):
        raise ValueError("different training bank")
    return Features(torch.cat([features.rows,load_file(str(path))["questions"]]),features.lines+qs,features.revision)


def run(args):
    if args.output.exists():
        raise FileExistsError("old lessons")
    processor,model,b = load(args.model,threads=args.threads)
    reset(model)
    pipe = Passage(model,processor.tokenizer)
    survey = Survey(b["width"],pipe.scale).eval().requires_grad_(False)
    qs = materials()
    begin = time.perf_counter()
    vectors = batches(pipe,survey,qs,args.batch,True)
    config = dict(revision=b["revision"],source=file_id(__file__),extractor=file_id(semantic.__file__),
                  fingerprint=fingerprint(qs),n=len(qs),training_only=True)
    save_file({"questions":vectors},str(args.output),metadata={"config":json.dumps(config)})
    return dict(config=config,base=b,resources=resources(),seconds=time.perf_counter()-begin,sha256=file_id(args.output))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("output",type=Path)
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
