"""Train only the shared reference adapter. Hard-label runs are diagnostic controls."""
import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import time

import torch
from torch.nn import functional as F

from . import reference_course as course,reference_teach as teach,reference_student as student


PHASES = ("train","dev","new")
SEEDS = (7079,32503,113197)


def check(raw,items,manifest):
    if (sha256(raw).hexdigest()!=manifest["digest"] or teach.checksum(items)!=manifest["items"]
            or len(items)!=manifest["n"]):
        raise ValueError("prior table does not match the questions or experiment")
    return teach.unpack(raw,items)


def priors(path,phase,items):
    info = json.loads(path.read_bytes())
    name = PHASES[phase]
    data = path.with_name("priors-"+name+".bin").read_bytes()
    return check(data,items,info["splits"][name])


def training(path):
    rows = list(course.examples(0))
    queries = [q for q,_,_ in rows]
    words,count = student.batch(queries)
    if path:
        soft = priors(path,0,queries)
        target = torch.nn.utils.rnn.pad_sequence([torch.tensor(t["scores"]) for t in soft],batch_first=True)
    else:
        target = F.one_hot(torch.tensor([answer for _,answer,_ in rows]),int(count.max())+1).float()
    return queries,words,count,target


def train(out,seed,manifest=None,steps=480):
    start = time.monotonic()
    if out.exists() or out.is_symlink() or seed not in SEEDS:
        raise ValueError("need a registered seed and new destination")
    torch.manual_seed(seed)
    queries,words,count,target = training(manifest)
    reader = student.Reader()
    opt = torch.optim.AdamW(reader.parameters(),lr=.003,weight_decay=.01)
    rng = torch.Generator().manual_seed(seed+7)
    progress = []
    losses = []
    for step in range(steps):
        opt.param_groups[0]["lr"] = .003*(.15+.85*math.cos(.5*math.pi*step/steps)**2)
        order = torch.randint(len(count),(48,),generator=rng)
        logits = reader(words[order],count[order])
        logp = logits.log_softmax(-1).masked_fill(torch.isneginf(logits),0.)
        loss = -(target[order,:logp.size(1)]*logp).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(),1,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if (step+1)%80==0 or step+1==steps:
            progress.append([step+1,round(sum(losses)/len(losses),7)])
            losses.clear()
    batch = dict(seed=seed,batch=48,steps=steps,teacher="soft" if manifest else "labels",
                 cases=len(count),items=teach.checksum(queries),algorithm=student.digest(__file__),
                 targets=sha256(target.numpy().tobytes()).hexdigest())
    if manifest:
        source = json.loads(manifest.read_bytes())
        batch.update(priors=source["splits"]["train"]["digest"],model=source["teacher"]["revision"])
    meta = student.save(out,reader,batch)
    return dict(meta,parameters=sum(p.numel() for p in reader.parameters()),training=progress,
                seconds=round(time.monotonic()-start,5))


def stats(cases,chosen,probabilities=None,teacher=None):
    def metric(which):
        return [sum(chosen[i]==truth[i] for i in which),len(which)]
    n = len(chosen)
    if len(cases)!=n:
        raise ValueError("one answer per case required")
    truth = [k for q,k,r in cases]
    unknown = [len(q.candidates) for q,k,r in cases]
    groups = defaultdict(list)
    by_wording = defaultdict(list)
    for i,(q,k,r) in enumerate(cases):
        groups[(q.candidates,q.report)].append(i)
        by_wording[r].append(i)
    pairs = [(a[0],a[1]) for a in groups.values() if len(a)==2 and truth[a[0]]!=truth[a[1]]]
    certain = [i for i in range(n) if truth[i]!=unknown[i]]
    missing = [i for i in range(n) if truth[i]==unknown[i]]
    guessed = [i for i in range(n) if chosen[i]!=unknown[i]]
    record = dict(overall=metric(range(n)),named=metric(certain),unknown=metric(missing),
                  wrong_assertions=sum(chosen[i]!=unknown[i] for i in missing),asserted=metric(guessed),
                  pairs=[sum(chosen[i]==truth[i] and chosen[j]==truth[j] for i,j in pairs),len(pairs)],
                  switches=sum(chosen[i]!=chosen[j] for i,j in pairs),
                  by_wording={k:metric(v) for k,v in by_wording.items()},
                  larger=metric([i for i,k in enumerate(unknown) if k>5]))
    if teacher is not None:
        wrong = [i for i in range(n) if teacher[i]!=truth[i]]
        record.update(copied=[sum(chosen[i]==teacher[i] for i in wrong),len(wrong)],
                      repaired=metric(wrong),agreement=sum(x==y for x,y in zip(teacher,chosen)))
    if probabilities is not None:
        confidence = [max(p) for p in probabilities]
        brier = sum(sum((v-int(j==k))**2 for j,v in enumerate(p)) for p,k in zip(probabilities,truth))/n
        ce = -sum(math.log(max(1.e-8,p[k])) for p,k in zip(probabilities,truth))/n
        record.update(brier=brier,nll=ce,ties=sum(v.count(max(v))>1 for v in probabilities),
                      confidence=sum(confidence)/n,
                      top90=metric([i for i,c in enumerate(confidence) if c>=.90]))
    return record


@torch.inference_mode()
def distribution(model,questions):
    groups = []
    for i in range(0,len(questions),64):
        words,names = student.batch(questions[i:i+64])
        p = model(words,names).softmax(-1)
        groups.extend([v[:k+1].tolist() for v,k in zip(p,names.tolist())])
    return groups


def prediction(probs):
    return [max(range(len(p)),key=p.__getitem__) for p in probs]


def measure(manifest,phase,weights):
    start = time.monotonic()
    cases = list(course.examples(phase))
    qs = [q for q,_,_ in cases]
    rows = priors(manifest,phase,qs)
    soft = [r["scores"] for r in rows]
    teacher = prediction(soft)
    result = {"teacher":stats(cases,teacher,soft)}
    result["teacher"].update(outside=sum(r["outside"] for r in rows),
                             mean_mass=sum(r["mass"] for r in rows)/len(rows))
    mentions = [[i for _,i in student.spans(q)[0] if i>=0] for q in qs]
    for key,ix in (("first",0),("last",-1)):
        selected = [m[ix] if m else len(q.candidates) for m,q in zip(mentions,qs)]
        result[key] = stats(cases,selected)
    chance = sum(1/(len(q.candidates)+1) for q in qs)/len(qs)
    shuffle = Random(4917)
    perms = [shuffle.sample(range(len(q.candidates)),len(q.candidates)) for q in qs]
    reordered = [replace(q,candidates=tuple(q.candidates[i] for i in p)) for q,p in zip(qs,perms)]
    def rename(q,i):
        changed = {k:"札"+str(i*12+j).zfill(4) for j,k in enumerate(q.candidates)}
        msg,query = q.report,q.question
        for a,b in changed.items():
            msg,query = msg.replace(a,b),query.replace(a,b)
        return replace(q,candidates=tuple(changed.values()),report=msg,question=query)
    renamed = [rename(q,i) for i,q in enumerate(qs)]
    ids = {}
    torch.manual_seed(SEEDS[0])
    for path in [None,*weights]:
        if path:
            adapter = student.load(path)
            model = adapter.model
            key = path.stem
            ids[key] = adapter.revision
        else:
            key,model = "untrained",student.Reader().eval()
        probs = distribution(model,qs)
        rev = distribution(model,reordered)
        alt = distribution(model,renamed)
        picked = prediction(probs)
        out = result[key] = stats(cases,picked,probs,teacher)
        out.update(order_error=max(abs(x[j]-y[i]) for x,y,p in zip(probs,rev,perms)
                                   for i,j in enumerate(p+[len(p)])),
                   name_error=max(abs(a-b) for x,y in zip(probs,alt) for a,b in zip(x,y)))
    return dict(phase=PHASES[phase],chance=chance,ids=ids,cases=len(cases),items=teach.checksum(qs),
                results=result,seconds=round(time.monotonic()-start,5))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    t = commands.add_parser("train")
    t.add_argument("out",type=Path)
    t.add_argument("seed",type=int,choices=SEEDS)
    t.add_argument("--soft",type=Path)
    r = commands.add_parser("measure")
    r.add_argument("manifest",type=Path)
    r.add_argument("phase",choices=PHASES)
    r.add_argument("weights",type=Path,nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode=="train":
        info = train(args.out,args.seed,args.soft)
    else:
        info = measure(args.manifest,PHASES.index(args.phase),args.weights)
    print(json.dumps(info,allow_nan=False,indent=2))
