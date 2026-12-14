"""Offline practice with the same state layout used by the resident.

This file is for training only. It reuses search forecasts and actual binary
returns collected by inquiry_data. Text banks are never opened by the actor.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random
import sys
import time

from safetensors.torch import load_file,save_file
import torch

from . import encounters,joint,joint_world,inquiry_fit,relay_run,texture
from .backbone import file_id,resources


def parser():
    p = relay_run.parser()
    for key in ("forecast","filter"):
        p.add_argument(key,type=Path)
    return p


def stamp(models,args):
    return dict(resident=models.contract,reasoning=file_id(args.reasoning),forecast=file_id(args.forecast),
                filter=file_id(args.filter),surface=file_id(texture.__file__),
                processor=file_id(joint.__file__))


def varied(seed):
    """Vary whole experiences and sentence order in the practice world.

    This procedure synthesizes extra *training* examples. None of these
    alternatives or slot indices is available to the running reader.
    """
    s = joint_world.story("fit",seed,"ordinary")
    rng = Random(seed+81331)
    # Recover which fictional groups were used from the practice generator,
    # without interpreting a sentence. The live path has no such information.
    a,b = Random(seed+831748).sample(range(len(encounters.IDENTITIES["fit"])),2)
    group,other = (encounters.IDENTITIES["fit"][i] for i in (a,b))
    def choose(items,**fields):
        return rng.choice(items).format(**fields)
    def official(g,d,initial):
        if d==7:
            return choose(("{g}要等通知才能定日子。","关于{g}，主办方还没有决定具体时间。",
                           "{g}时间不确定。","{g}还没安排在哪天。"),g=g)
        return choose(("{g}的时间定在{d}。","{d}见，{g}的安排确认了。","{g}确定是{d}。",
                       "收到一条通知，{g}定在{d}。","活动安排，{g}是{d}。",
                       "{g}，组织者确认的日期是{d}。","{g}会在{d}举行。",initial),
                      d=encounters.DATES[d],g=g)
    opening = list(s.before)
    for row,g,date in ((s.original,group,s.old),(s.offset,other,s.other)):
        if rng.random()<.65:
            opening[row] = official(g,date,opening[row])
    revision = official(group,s.last,s.attachment) if rng.random()<.7 else s.attachment
    kind = (("还是上回的安排，{g}的文件多存了一份。","{g}附件是原件的副本。",
             "转发{g}之前的日程，没改动。","原来的{g}文件，日期没变。","又收到{g}旧的附件。")
            if s.copy else ("日程文件有更新，关于{g}。","有份刚发出来的{g}时间表。",
                           "{g}的新安排上传了。","新的附件是{g}的。","分享了{g}最新版文件。"))
    if rng.random()<.8:
        opening[s.pointer] = choose(kind,g=group)
    involved = s.actors
    # Lexically confusable opposites, including the actor before or after the verb.
    receipt = (("已点开","没点开"),("读过","未读"),("查看了","没有查看"),
               ("看了","还没看"),("已经看过","没看过"),("读了","尚未读"),
               ("确认看过","表示没看"),("已读","未读"),("打开过","没打开过"))
    subjects = ("刚才的文件","这份通知","附件","时间表","日程","那条公告")
    def style(person):
        text = rng.choice(("{p}{r}{v}。","{p}说自己{r}{v}。","{v}，{p}{r}。",
                           "群消息，{p}{r}{v}。","{p}刚上线，{r}{v}。","{v}显示{p}{r}。"))
        source = rng.choice(subjects)
        return tuple(text.format(p=person,r=r,v=source) for r in rng.choice(receipt))
    pair = [style(p) for p in involved]
    reports = tuple(tuple(pair[i][int(i!=seen)] for i in s.order) for seen in range(2))
    q = list(s.prompts)
    first = ("{g}最开始是哪一天？","最早，{g}是什么时间？","{g}第一次公布的时间呢？",
             "一开始{g}在周几？","最初，{g}安排周几？","{g}原来的日程是周几？",
             "还没修订时，{g}说的是哪天？","{g}当时通知里的日期是哪天？")
    updated = ("{g}是周几，按最新的来。","最近一次的日程中，{g}哪天举行？","{g}现在的日期呢？",
               "最后一次通知，{g}是周几？","照当前安排，哪天去{g}？","我想去{g}，最新时间是何时？",
               "现在，{g}哪一天？","新的安排里{g}在周几？","{g}目前的时间是哪天？")
    belief = ("从{p}的角度，{g}是哪天？","{g}安排在哪天，按{p}的理解？",
              "站在{p}那边看，{g}是哪天？","{p}现在怎么想，周几去{g}？",
              "问{p}的话，{g}会是哪一天？","{p}认为{g}是周几？","{g}，{p}猜在哪天？",
              "只考虑{p}读过的通知，{g}会在周几？","{p}应该觉得{g}是周几吧？")
    for i,variants in enumerate((first,updated,belief,belief,updated)):
        if rng.random()<.85:
            q[i] = choose(variants,g=other if i==4 else group,p=involved[i-2] if i in (2,3) else "")
    if rng.random()<.8:
        s = replace(s,after=reports[s.reader],witness_forms=reports)
    return replace(s,before=tuple(opening),attachment=revision,prompts=tuple(q))


def rows(story,events):
    # Missing outcomes are never presented as tokens to the controller.
    before = story.before
    current = before+(story.attachment,)+story.after
    miss = before+story.after
    if len(current)>8:
        raise ValueError("too many observations")
    def align(history,times):
        return [0]*(8-len(history))+[events[s] for s in history],[0.]*(8-len(history))+list(times)
    gap = story.elapsed[:len(before)]
    end = story.elapsed[-2:]
    outcomes = (align(before,gap),align(current,gap+(.4,)+end),align(miss,gap+(end[0]+.4,end[1])))
    # Full and empty-file branches share exactly the same late questions.
    support = [[8-n+s for s in story.sources(have)] for n,have in ((len(current),True),(len(miss),False))]
    known = (story.old,)*4+(story.other,)
    eventual = story.facts()
    usefulness = sum(a!=b for a,b in zip(known,eventual,strict=True))/len(known)
    return ([t[0] for t in outcomes],[t[1] for t in outcomes],support,(eventual,known),usefulness)


def encode(stream,items,question):
    rows = []
    for i in range(0,len(items),192):
        rows.append(joint.percept(stream,items[i:i+192],question=question))
    values = torch.cat(rows)
    if not values.isfinite().all():
        raise ValueError("nonfinite vector")
    return values


@torch.no_grad()
def collect(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    if not 128<=args.count<=8192 or args.output.exists():
        raise ValueError("use fresh bounded data")
    models = relay_run.load(args)
    stream = models.stream
    reader,_,filter_source = inquiry_fit.restore(args.filter,args.forecast)
    if filter_source["training_sha256"]!=file_id(args.sources):
        raise ValueError("expected the fitting trajectories")
    prior = {k:x[:args.count] for k,x in load_file(args.sources).items()}
    n = len(prior["history"])
    if n!=args.count:
        raise ValueError("missing real outcomes")
    stories = [(varied(args.seed+j) if args.varied else joint_world.story("fit",args.seed+j,"ordinary"))
               for j in range(n)]
    lines = sorted({line for s in stories for line in (*s.before,s.attachment,*s.after)})
    questions = sorted({line for s in stories for line in s.prompts})
    print("texts",len(lines),len(questions),file=sys.stderr,flush=True)
    sentence = {x:i+1 for i,x in enumerate(lines)}
    query = {x:i for i,x in enumerate(questions)}
    states = list(zip(*(rows(s,sentence) for s in stories),strict=True))
    notices = encode(stream,lines,False)
    prompts = encode(stream,questions,True)
    mapping = torch.tensor([[query[q] for q in s.prompts] for s in stories])
    print("encoded",len(notices),len(prompts),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    # The last tool transition has a random practice action. Its outcome
    # enters the post-lookup view only. A partial branch may omit a read.
    opening,returning = [],[]
    for i in range(0,n,128):
        prior_rows = {k:v[i:i+128] for k,v in prior.items()}
        state = reader.read(prior_rows["history"],prior_rows["received"])[:,-1]
        q = prior_rows["later"][:,:1]
        y = prior_rows["labels"][:,:1]
        opening.append(state)
        returning.append(reader.branch(state,q,y)[:,0])
    values = dict(events=torch.cat([notices.new_zeros(1,notices.size(1)),notices]),
                  prompt=prompts,mapping=mapping,where=torch.tensor(states[0]),
                  dt=torch.tensor(states[1],dtype=torch.float32),target=torch.tensor(states[2]),
                  answers=torch.tensor(states[3]),worth=torch.tensor(states[4]),
                  before=torch.cat(opening),after=torch.cat(returning),
                  ways=prior["later"][:,:2].contiguous(),actual=prior["labels"][:,:2].contiguous())
    cfg = dict(model=stamp(models,args),source=file_id(__file__),generator=file_id(joint_world.__file__),
               practice=file_id(args.sources),split="fit",samples=n,seed=args.seed,
               varied=args.varied,distinct=[len(lines),len(questions)],train_useful=int((values["worth"]>0).sum()))
    save_file(values,args.output,metadata={"study":json.dumps(cfg)})
    return dict(protocol=cfg,output=file_id(args.output),elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = parser()
    cli.add_argument("sources",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--count",type=int,default=8192)
    cli.add_argument("--varied",action="store_true")
    cli.set_defaults(seed=1810231)
    print(json.dumps(collect(cli.parse_args()),indent=2,allow_nan=False))
