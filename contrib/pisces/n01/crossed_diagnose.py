"""After evaluation only. Match episodes and change one source of novelty."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random

import torch

from .backbone import file_id,resources
from .crossed_hold import wording
from .crossed_scene import episodes
from .resident import Resident
from .weave_fit import prepare,restore


def control(base,candidate,rng):
    def draw(group,n):
        return tuple(rng.sample(group,n))
    other = dict(topics=draw(candidate.topics,len(base.topics)),names=draw(candidate.names,len(base.names)),
                 plans=draw(candidate.plans,len(base.plans)),pending=draw(candidate.pending,len(base.pending)),
                 reports=draw(candidate.reports,len(base.reports)),answers=candidate.answers,
                 questions=tuple(draw(t,len(u)) for t,u in zip(candidate.questions,base.questions,strict=True)))
    return {**{key:replace(base,**{key:other[key]}) for key in other if other[key]!=getattr(base,key)},
            "all":replace(base,**other)}


def mark(base):
    # Render another, aligned examiner copy that only holds identities.
    return replace(base,names=tuple("p"+str(i) for i in range(len(base.names))),
                   topics=tuple("t"+str(i) for i in range(len(base.topics))),
                   plans=("{g}|record",)*len(base.plans),pending=("{g}|record",)*len(base.pending),
                   reports=("{g}|{p}",)*len(base.reports),
                   questions=tuple(("{group}|{friend}",)*len(q) for q in base.questions))


def materials(count,seed):
    rows = {}
    base = wording("dev")
    rng = Random(seed+2041)
    for block in range(0,count,16):
        versions = {"development":base,"trace":mark(base)}
        for method in ("dates","places"):
            rendered = control(base,wording(method),rng)
            versions.update({method+"-"+k:v for k,v in rendered.items()})
        for k,v in versions.items():
            group = list(episodes(v,seed+block,min(16,count-block)))
            rows.setdefault(k,[]).extend(group)
    for k,data in rows.items():
        for (a,b),(x,y) in zip(data,rows["development"],strict=True):
            for before,after in ((a,x),(b,y)):
                if (before.sources!=after.sources or before.labels!=after.labels or
                        before.changed!=after.changed or
                        [t for _,t in before.observations]!=[t for _,t in after.observations]):
                    raise ValueError("the substitution changed the underlying event")
    return rows


def tally(chosen,labels):
    result = dict(right=0,same_person_other_topic=0,other_person_same_topic=0,
                  both_different=0,announcement_same=0,announcement_other=0)
    correct = []
    for row,selected in zip(labels,chosen.tolist(),strict=True):
        hits = 0
        for j in row.changed:
            topic,who = row.questions[j].split("|")
            actual,person = row.observations[selected[j]][0].split("|")
            if person=="record":
                code = "announcement_same" if actual==topic else "announcement_other"
            elif who==person and topic==actual:
                code = "right"
                hits += 1
            elif who==person:
                code = "same_person_other_topic"
            else:
                code = "other_person_same_topic" if topic==actual else "both_different"
            result[code] += 1
        correct.append(hits==2)
    result["pairs"] = int(torch.tensor(correct).reshape(-1,2).all(-1).sum())
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    agent = Resident(*args.inputs)
    models = [restore(agent,p)[0] for p in args.network]
    groups = materials(args.count,args.seed)
    labels = [v for t in groups.pop("trace") for v in t]
    output = {}
    for tag,pairs in groups.items():
        batch = prepare(agent,pairs)
        results = []
        for model in models:
            arms = {}
            for name,flag in [("normal",True),("unordered",False)]:
                predictions = torch.cat([batch.read(index,agent.decoder,model,ordered=flag).scores.argmax(-1)
                                         for index in torch.arange(len(labels)).split(48)])
                arms[name] = tally(predictions,labels)
            results.append(arms)
        output[tag] = results
    return dict(program=file_id(__file__),count=args.count,seed=args.seed,models=[file_id(p) for p in args.network],
                results=output,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs",nargs=4,type=Path)
    cli.add_argument("network",nargs="+",type=Path)
    cli.add_argument("--count",type=int,default=192)
    cli.add_argument("--seed",type=int,default=51017)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
