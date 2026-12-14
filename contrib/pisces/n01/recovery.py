"""Reproduce one decision through independent save, resume and replay processes.

Three different entry points use the same frozen observer and policy.
The resume path is given opaque checkpoints and only the newly released
percepts and delayed questions. Rebuilding deliberately reuses an external
synthetic record and a table of frozen text features; this is charged
separately. Plaintext never enters a Life snapshot. No effect is dispatched
outside this local experiment.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import time

from safetensors.torch import load_file,save_file
import torch

from .backbone import file_id,resources
from .continuity import Life,Mark,interpret
from .event_fit import load_model
from .idle_fit import restore
from .idle_runtime import World
from .idle_scene import generate
from .initiative import choose,encode
from .semantic import read_file


def digest(*items):
    return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def snapshot(model,policy):
    return digest(file_id(model),file_id(policy))


def issue(agent,reader,policy):
    surface = encode(reader,agent.state,agent.rights())
    suggestion = choose(policy(surface).estimate(),surface.permitted,.15).item()
    if suggestion!=-1:
        agent.propose(suggestion,ttl=10.)
    return suggestion


def replay(record,world,policy,contract):
    agent = Life(world.memory,contract)
    for item in record:
        text,elapsed,event,enabled = item
        agent.observe(Mark(event,"observation",enabled),world.obs[world.index[text]],elapsed)
    slot = issue(agent,world.resolver,policy)
    return agent,slot


def decide(net,state,questions):
    result = net(state,questions[None])
    return [x[0].tolist() for x in (result.word.argmax(-1),result.forecast.sigmoid(),result.policy.argmax(-1))]


def apply(agent,model,policy,later,observation,questions):
    # All ordinary inferences below depend only on the retained state.
    ticket = agent.pending
    current = agent.state.clone()
    disposition = later["disposition"]
    if ticket is None:
        if disposition!="idle":
            raise ValueError("unexpected reply")
        status = "idle"
        agent.advance(2.)
    elif disposition=="withdrawn":
        agent.revoke([ticket.target])
        status = agent.settle(ticket,"timeout",1.)
    elif disposition=="interrupted":
        agent.observe(Mark(later["event"],"observation",False),observation,1.)
        status = agent.settle(ticket,"timeout",1.)
    elif disposition=="received":
        status = agent.settle(ticket,"received",2.,Mark(later["event"],"receipt",False),observation)
    else:
        status = agent.settle(ticket,"timeout",12. if disposition=="expired" else 2.)
    # Evaluate a hypothetical replacement and a read of an earlier episode.
    # Neither one is allowed to affect live evidence or wall time.
    before = decide(model,current,questions)
    prior = agent.digest()
    if observation.any():
        speculative = interpret(agent.memory,agent.state,observation)
        _ = decide(model,speculative.state,questions)
    recalled = None
    if agent.archive:
        previous = agent.recall()
        recalled = decide(model,previous.state,questions)
        previous.state.zero_()
    if agent.digest()!=prior:
        raise ValueError("replay affected the live state")
    agent.think(1 if observation.any() else 0)
    outcome = decide(model,agent.state,questions)
    fresh_read = issue(agent,model,policy)
    return dict(status=status,version=agent.version,seconds=agent.seconds,
                before=digest(before),after=digest(outcome),recalled=digest(recalled) if recalled else None,
                prior_action=before[2],action=outcome[2],digest=agent.digest(),internal=agent.internal,
                current_content_changed=bool((current[:,:,:-2]!=agent.state[:,:,:-2]).any()),
                next_slot=fresh_read)


def test_payload(index,case,slot,lookup,world):
    # The event is selected only after issue(). A withdrawal and a
    # preemption cancel the proposal before any request goes out.
    blank = world.obs.new_zeros(world.obs.size(-1))
    if slot==-1:
        return {"disposition":"idle"},blank
    phase = index%8
    if phase==0:
        return {"disposition":"withdrawn"},blank
    if phase==1:
        return {"disposition":"timeout"},blank
    if phase==2:
        return {"disposition":"expired"},blank
    if phase==3:
        return {"disposition":"interrupted","event":lookup[-1]},world.obs[world.index[case.noise]]
    source,line = case.reveal(slot)
    return {"disposition":"received","event":lookup[source]},world.obs[world.index[line]]


def begin(args,model,policy,contract):
    folder = args.folder
    folder.mkdir(mode=0o700,exist_ok=False)
    data = read_file(args.data,"dev")
    world = World(model,data)
    index,records,timeline = [],[],[]
    outputs = []
    questions,arrivals = [],[]
    rng = Random(args.seed^0x23FF1)
    sizes = []
    touched,recall,changed = [],[],[]
    cases = list(generate("dev",args.seed,args.trials,"conflict"))
    for i,case in enumerate(cases):
        ids = rng.sample(range(1,2**45),len(case.scene.messages)+2)
        record = [(text,sec,ids[source],ok) for (text,sec),source,ok in
                  zip(case.shown(),case.access,case.allowed,strict=True)]
        agent,slot = replay(record,world,policy,contract)
        records.append(record)
        path = folder/f"before-{i}.safetensors"
        token = agent.save(path)
        sizes.append(path.stat().st_size)
        index.append(token)
        exposed,content = test_payload(i,case,slot,ids,world)
        query = world.queries[[world.index[q.text] for q in case.future]]
        arrivals.append(content)
        timeline.append(exposed)
        questions.append(query)
        item = apply(agent,model,policy,exposed,content,query)
        outputs.append(item)
        recall.append(item["recalled"]==item["before"] if item["recalled"] else None)
        if item["status"]=="received":
            dates = [case.scene.evidence(q)[1].day for q in case.future]
            touched.append((sum(a==b for a,b in zip(item["prior_action"],dates)),
                            sum(a==b for a,b in zip(item["action"],dates))))
            changed.append(item["prior_action"]!=item["action"])
    new_file = folder/"after.safetensors"
    save_file(dict(questions=torch.stack(questions),observations=torch.stack(arrivals)),str(new_file))
    meta = dict(sha=index,contract=contract,revision=data.revision,releases=timeline,percepts=file_id(new_file))
    (folder/"handoff.json").write_text(json.dumps(meta))
    (folder/"external.json").write_text(json.dumps(records,ensure_ascii=False))
    (folder/"baseline.json").write_text(json.dumps(outputs))
    return dict(contract=contract,trials=args.trials,seed=args.seed,source=file_id(__file__),
                status=dict(Counter(o["status"] for o in outputs)),
                actions_on_updated_before_after=list(map(sum,zip(*touched))) if touched else [],
                changes_after_receipt=sum(changed),one_more_proposal=sum(o["next_slot"]!=-1 for o in outputs),
                recalled=recall.count(True),archive_count=sum(x is not None for x in recall),
                max_checkpoint=max(sizes),state_bytes=model.c.bytes,all_snapshots=sum(sizes),
                explicit_file=(folder/"external.json").stat().st_size,
                explicit_feature_bank=Path(args.data).stat().st_size,baseline_output=digest(outputs),
                handoff=file_id(folder/"handoff.json"))


def resume(args,model,policy,contract,meta):
    folder = args.folder
    new_file = folder/"after.safetensors"
    if (meta["contract"]!=contract or meta["percepts"]!=file_id(new_file)):
        raise ValueError("incompatible intervention or checkpoint policy")
    # A memory-mapped tensor can be contiguous but start inside a vector
    # alignment boundary. Match the live allocator before exact comparison.
    later = {k:v.clone() for k,v in load_file(str(new_file)).items()}
    if args.mode=="rebuild":
        records = json.loads((folder/"external.json").read_text())
        data = read_file(args.data,"dev")
        world = World(model,data)
    batches = []
    restore_seconds = 0.
    for i,(check,intervention,q,x) in enumerate(zip(meta["sha"],meta["releases"],later["questions"],
                                                   later["observations"],strict=True)):
        start = time.perf_counter()
        if args.mode=="rebuild":
            life,_ = replay(records[i],world,policy,contract)
        else:
            life = Life.load(folder/f"before-{i}.safetensors",model.memory,contract,check)
        restore_seconds += time.perf_counter()-start
        batches.append(apply(life,model,policy,intervention,x,q))
    # Read the comparison only after processing every restored case.
    before = json.loads((folder/"baseline.json").read_text())
    match = [a==b for a,b in zip(before,batches,strict=True)]
    if not all(match):
        raise ValueError("restore mismatch")
    return dict(mode=args.mode,matched=sum(match),n=len(batches),restore_seconds=restore_seconds,
                output=digest(batches),contract=contract,plaintext_access=args.mode=="rebuild",
                same_forecasts_and_actions=True,source=file_id(__file__))


@torch.no_grad()
def run(args):
    start = time.perf_counter()
    torch.set_num_threads(1)
    if args.mode=="live":
        if args.data is None or args.trials<=0:
            raise ValueError("provide development assets")
        revision = read_file(args.data,"dev").revision
    else:
        if file_id(args.folder/"handoff.json")!=args.handoff:
            raise ValueError("pin the input manifest")
        meta = json.loads((args.folder/"handoff.json").read_text())
        revision = meta["revision"]
        if (args.data is not None)!=(args.mode=="rebuild"):
            raise ValueError("a snapshot restoration cannot use the text feature table")
    model,info = load_model(args.resolver,revision)
    if args.data and file_id(args.data)!=info["dev_sha256"]:
        raise ValueError("different feature data")
    policy,_ = restore(args.policy,args.resolver)
    contract = snapshot(args.resolver,args.policy)
    output = begin(args,model,policy,contract) if args.mode=="live" else resume(args,model,policy,contract,meta)
    return dict(**output,elapsed=time.perf_counter()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode",choices=("live","restore","rebuild"))
    for name in ("resolver","policy","folder"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--handoff")
    cli.add_argument("--seed",type=int,default=5886533)
    cli.add_argument("--trials",type=int,default=96)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
