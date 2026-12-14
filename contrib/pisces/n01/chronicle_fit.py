"""Test genuine retrieval of a previous judgment and its subsequent revision."""
import argparse
import json
from pathlib import Path
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from .backbone import file_id,resources
from .chronicle import Association,features,recall
from .contrasts import candidates
from .consult_score import interval
from .event_fit import load_model
from .idle_fit import restore
from .idle_runtime import World
from .lived import panel,visit
from .recovery import snapshot
from .semantic import read_file


def fit(data,y,seed,augment=False):
    torch.manual_seed(seed)
    net = Association(data.size(2)//2)
    opt = torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    for step in range(600):
        ids = torch.randint(0,len(y),(64,))
        x = data[ids]
        if augment:
            # The same cue may be longer or less direct, diluting its
            # similarity to every experience. Perturb all candidates alike.
            common = torch.randn(len(ids),1,x.size(-1))*.25
            strength = .5+.6*torch.rand(len(ids),1,1)
            x = x*strength+common
        loss = F.cross_entropy(net(x),y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.requires_grad_(False).eval()


def cosine(data,threshold):
    strength,closest = data.mean(-1).max(1)
    return torch.where(strength>threshold,closest,torch.full_like(closest,data.size(1)))


def threshold(training,y):
    thresholds = torch.arange(-3.,9.,.05)
    quality = [(cosine(training,v)==y).float().mean() for v in thresholds]
    return float(thresholds[torch.stack(quality).argmax()])


def action(model,state,q):
    return torch.cat([model(x,y[:,None]).policy[:,0].argmax(-1)
                      for x,y in zip(state.split(128),q.split(128),strict=True)])


@torch.no_grad()
def evaluate(net,model,data,cutoff,mode="raw"):
    signals = candidates(model,data.episodes,data.cues)[mode]
    pred = net(signals).argmax(1)
    k = data.episodes.before.size(1)
    initial,effect = signals.chunk(2,-1)
    treatments = dict(learned=pred,closest=cosine(signals,cutoff),
                      no_act=net(torch.cat([initial*0,effect],-1)).argmax(1),
                      no_effect=net(torch.cat([initial,effect*0],-1)).argmax(1),
                      no_history=torch.full_like(pred,k),wrong_slot=torch.where(pred<k,(pred+1)%k,pred),
                      perfect_address=data.correct)
    metrics,target = {},{}
    match = data.correct<k
    changed = match&(data.old_choice!=data.new_choice)
    for label,where in treatments.items():
        selected = recall(data.episodes,where)
        past = action(model,selected.prior,data.cues)
        later = action(model,selected.revised,data.cues)
        known = match&selected.present
        address = where==data.correct
        old = known&(past==data.old_choice)
        new = known&(later==data.new_choice)
        fact = known&(later==data.truth)
        both = old&new&address
        decline = ~match&~selected.present
        joint = both|decline
        target[label] = joint[::2].float()+joint[1::2].float()
        metrics[label] = dict(n=len(pred)//2,relevant_recalled=int((match&address).sum()),
                              wrong_interpretation=int((known&~address).sum()),
                              missed=int((match&~selected.present).sum()),
                              unrelated_declined=int(decline.sum()),unrelated_claimed=int((~match&selected.present).sum()),
                              prior_own=int(old.sum()),revised_own=int(new.sum()),current_correct=int(fact.sum()),
                              identified_both=int(both.sum()),changed_n=int(changed.sum()),
                              changed_both=int((changed&both).sum()),paired_success=int((joint[::2]&joint[1::2]).sum()))
    differences = {name:interval((target["learned"]-row)/2) for name,row in target.items() if name!="learned"}
    return dict(conditions=metrics,differences=differences,
                unit="One archive of three earlier visits, with one related cue and one uninvestigated subject.")


def run(args):
    if args.output.exists():
        raise FileExistsError("keep previous readouts")
    torch.set_num_threads(1)
    start = time.perf_counter()
    bank = read_file(args.training,"fit")
    dev = read_file(args.development,"dev")
    model,prior = load_model(args.resolver,bank.revision)
    if file_id(args.training)!=prior["fit_sha256"] or file_id(args.development)!=prior["dev_sha256"]:
        raise ValueError("other learning material")
    policy,_ = restore(args.policy,args.resolver)
    contract = snapshot(args.resolver,args.policy)
    forms = None
    if args.lessons:
        from .lessons import attach,curriculum
        bank = attach(args.lessons,bank)
        forms = curriculum()
    teacher = World(model,bank)
    earlier = visit(teacher,policy,"fit",args.seed+7,args.visits,contract)
    fit_set = panel(teacher,earlier,"fit",768,args.seed+17,True,forms)
    data = candidates(model,fit_set.episodes,fit_set.cues)[args.mode]
    cutoff = threshold(data,fit_set.correct)
    reader = fit(data,fit_set.correct,args.seed,args.augment)
    meta = dict(source={p:file_id(Path(__file__).with_name(p+".py"))
                        for p in ("chronicle","chronicle_fit","continuity","lived","idle_scene","recovery","contrasts")},
                resolver=file_id(args.resolver),policy=file_id(args.policy),contract=contract,seed=args.seed,
                lessons=file_id(args.lessons) if args.lessons else None,augment=args.augment,mode=args.mode,
                visits=args.visits,fit_selected=len(earlier),parameters=sum(p.numel() for p in reader.parameters()),
                trained_panels=768,cosine_threshold=cutoff,dev_seed=872113,dev_attempts=args.attempts,
                dev_panels=args.panels,bytes_per_event=fit_set.episodes.bytes_per_record,
                bytes_per_archive=fit_set.episodes.bytes_per_record*fit_set.episodes.before.size(1),
                scope="Only successfully visited and updated activity entries. Instantaneous one-click probes. "
                      "Structured ask for a past decision, with a calendar cue in Chinese. No stored answer tokens.")
    save_file(reader.state_dict(),str(args.output),metadata={"config":json.dumps(meta)})
    del fit_set,earlier
    testing = World(model,dev)
    retained = visit(testing,policy,"dev",meta["dev_seed"],args.attempts,contract)
    tasks = panel(testing,retained,"dev",args.panels,meta["dev_seed"]+1,False)
    result = evaluate(reader,model,tasks,cutoff,args.mode)
    return dict(protocol=meta,dev_qualifying_visits=len(retained),development=result,
                elapsed=time.perf_counter()-start,weights=file_id(args.output),resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("resolver","policy","training","development","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--seed",type=int,default=118483)
    cli.add_argument("--lessons",type=Path)
    cli.add_argument("--augment",action="store_true")
    cli.add_argument("--mode",choices=("raw","contrast","combined"),default="raw")
    cli.add_argument("--visits",type=int,default=1152)
    cli.add_argument("--attempts",type=int,default=640)
    cli.add_argument("--panels",type=int,default=128)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
