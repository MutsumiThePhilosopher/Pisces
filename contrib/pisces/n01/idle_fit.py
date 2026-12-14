"""Fit a voluntary inquiry policy from actual outcomes of earlier randomized queries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from .backbone import file_id,resources
from .consult_score import interval
from .event_fit import load_model
from .idle_runtime import World,names
from .idle_scene import generate
from .initiative import Inquiry,choose,outcomes
from .semantic import read_file


def train(visible,selected,gain,fresh,steps,seed):
    torch.manual_seed(seed)
    width,channels = visible.impression.size(2),visible.similarity.size(-1)
    net = Inquiry(width,channels)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00025)
    trace = []
    for step in range(1,steps+1):
        ids = torch.randint(0,len(gain),(64,))
        raw = net(visible.subset(ids))
        loss = outcomes(raw,selected[ids],gain[ids],fresh[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step%250==0 or step==1 or step==steps:
            trace.append([step,round(float(loss.detach()),5)])
            print(*trace[-1],file=sys.stderr,flush=True)
    return net.eval().requires_grad_(False),trace


def same_count(mask,count,seed):
    rng = torch.Generator().manual_seed(seed)
    eligible = torch.where(mask.any(1))[0]
    indices = eligible[torch.randperm(len(eligible),generator=rng)[:count]]
    output = torch.full((len(mask),),-1,dtype=torch.long)
    output[indices] = torch.multinomial(mask[indices].float(),1,generator=rng)[:,0]
    return output


def equal_number(values,mask,count):
    best,index = values.masked_fill(~mask,-torch.inf).max(1)
    selected = torch.full_like(index,-1)
    ids = best.topk(count).indices
    selected[ids] = index[ids]
    return selected


@torch.no_grad()
def evaluate(world,net,cases,condition,fee,seed):
    state,signals = world.arrive(cases)
    raw = net(signals)
    values = raw.estimate()
    allowed = signals.permitted
    bill = 2.1 if condition=="expensive" else fee
    inquiry = choose(values,allowed,bill)
    eligible = int((inquiry!=-1).sum())
    choices = dict(learned=inquiry,never=torch.full_like(inquiry,-1),
                   random=same_count(allowed,eligible,seed),
                   freshness=equal_number(raw.fresh.sigmoid(),allowed,eligible),
                   no_agreement=choose(net(signals,agreement=False).estimate(),allowed,bill),
                   no_similarity=choose(net(signals,similarity=False).estimate(),allowed,bill),
                   no_order=choose(net(signals,order=False).estimate(),allowed,bill))
    if condition!="mixed":
        choices = {k:v for k,v in choices.items() if k in ("learned","never","random","no_agreement")}
    # Commit every decision first. One real exposure per agent replica.
    released = {k:world.release(cases,state,select) for k,select in choices.items()}
    before = world.test(cases,state)
    reports,net_reward = {},{}
    for label,select in choices.items():
        changed,fresh = released[label]
        result = world.test(cases,changed) if changed is not state else before
        asked = select!=-1
        gain = result.utility()-before.utility()
        reward = gain-bill*asked.float()
        net_reward[label] = reward
        inspected = [int(s) for s in select if s>=0]
        categories = names(cases,select)
        target = torch.tensor([c.scene.messages[c.access[i-(8-len(c.access))]].group==c.independent[0]
                               if i>=0 else False for c,i in zip(cases,select.tolist(),strict=True)])
        reports[label] = dict(attempts=len(inspected),inspected_focus=int(target.sum()),outcomes=dict(categories),
                              fresh=int(fresh.sum()),correct=int(result.utility().sum()),
                              improved=int((gain>0).sum()),harmed=int((gain<0).sum()),
                              expected_gain=float(reward.mean()),joint=int(result.all_right().sum()),
                              other_action_changes=int((result.action[:,[0,2,3,5]]!=before.action[:,[0,2,3,5]]).sum()),
                              retired_entries=int((~allowed&signals.valid).sum()))
    contrasts = {k:interval(net_reward["learned"]-net_reward[k]) for k in choices if k!="learned"}
    return dict(count=len(cases),fee=bill,total_official=2*len(cases),baseline=int(before.utility().sum()),
                checks=reports,paired=contrasts),inquiry


def versions():
    return {name:file_id(Path(__file__).with_name(name+".py")) for name in
            ("idle_runtime","idle_scene","initiative","idle_fit")}


def restore(path,resolver):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["protocol"])
    if (meta["resolver"]!=file_id(resolver) or meta["files"]["initiative"]!=versions()["initiative"]):
        raise ValueError("wrong policy")
    model = Inquiry(meta["width"],meta["channels"])
    model.load_state_dict(load_file(str(path)),strict=True)
    return model.eval().requires_grad_(False),meta


def run(args):
    if args.output.exists():
        raise FileExistsError("retain earlier inquiry")
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    bank = read_file(args.training,"fit")
    dev = read_file(args.development,"dev")
    resolver,prior = load_model(args.resolver,bank.revision)
    if prior["fit_sha256"]!=file_id(args.training) or prior["dev_sha256"]!=file_id(args.development):
        raise ValueError("different semantic data")
    teacher = World(resolver,bank)
    episodes = list(generate("fit",args.train_seed,args.histories))
    observations,where,gain,fresh = teacher.collect(episodes,args.train_seed+53)
    net,trace = train(observations,where,gain,fresh,args.steps,args.seed)
    spec = dict(files=versions(),resolver=file_id(args.resolver),width=resolver.c.hidden,
                channels=len(resolver.c.channels),seed=args.seed,train_seed=args.train_seed,
                trial_seed=args.trial_seed,histories=args.histories,dev=args.trials,steps=args.steps,
                fee=args.fee,training_gain=dict(Counter(gain.tolist())),training_fresh=int(fresh.sum()),
                trainable=sum(x.numel() for x in net.parameters()),threads=args.threads,
                teacher="One random exposure. Offline action improvement on two subsequent calendar questions.",
                scene="Simulated detail link on an entry. No question at choice time, explicit rights.")
    save_file(net.state_dict(),str(args.output),metadata={"protocol":json.dumps(spec)})
    policy,_ = restore(args.output,args.resolver)
    sandbox = World(resolver,dev)
    reports,selections = {},{}
    for condition in ("mixed","conflict","resolved","aligned","invisible","refused","expensive"):
        trials = list(generate("dev",args.trial_seed,args.trials,condition))
        reports[condition],selections[condition] = evaluate(sandbox,policy,trials,condition,args.fee,args.trial_seed+53)
    if not torch.equal(selections["invisible"],selections["aligned"]):
        raise ValueError("unseen date influenced inquiry")
    return dict(protocol=spec,training=trace,reports=reports,unseen_changes_do_not_leak=True,
                checkpoint=file_id(args.output),seconds=time.perf_counter()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("resolver","training","development","output"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--seed",type=int,default=31081)
    cli.add_argument("--train-seed",type=int,default=731877)
    cli.add_argument("--trial-seed",type=int,default=41707)
    cli.add_argument("--histories",type=int,default=8192)
    cli.add_argument("--trials",type=int,default=512)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--steps",type=int,default=1200)
    cli.add_argument("--fee",type=float,default=.15)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
