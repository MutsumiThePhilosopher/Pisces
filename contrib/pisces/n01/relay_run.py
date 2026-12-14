"""Use the same clock, observed event state and proposals for an entire visit.

The environment handles authorization changes, omitted observations, service
timing, and the calendar. The actor receives one possible return only.
Results are scored after the last operation, including explicit deferrals.
"""
import argparse
from collections import Counter
from dataclasses import dataclass,asdict
import hashlib
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import time

import torch

from .backbone import file_id,resources
from .relay import Loop,Models,Result
from .relay_world import Calendar,scenes
from .service import Status


@dataclass(frozen=True)
class Condition:
    idle: str = "learned"
    confirm: bool = True
    trust: str = "scalar"
    publish: str = "active"
    limit: int | None = None
    reboot: bool = False

    def __post_init__(self):
        if self.idle not in ("learned","random","none") or self.publish not in ("active","off","other"):
            raise ValueError("unknown condition")


def persist(agent):
    with TemporaryDirectory() as folder:
        root = Path(folder)/"bundle"
        strong = agent.save(root)
        other = Loop.resume(agent.models,root,strong)
        if (agent.life.digest()!=other.life.digest() or agent.operations!=other.operations
                or agent.trust.updates!=other.trust.updates or agent.mode!=other.mode
                or (agent.trust.memory.f!=other.trust.memory.f).any()
                or (agent.published is None)!=(other.published is None)
                or (agent.published is not None and not torch.equal(agent.published,other.published))):
            raise ValueError("recovery mismatch")
        return other,sum(f.stat().st_size for f in root.iterdir())


def idle(agent,scene,condition,rng,record):
    free = torch.where(agent.life.rights()[0])[0].tolist()
    override = None
    if condition.idle=="none" or not free:
        override = -1
    elif condition.idle=="random":
        # Match whether the curiosity policy would spend a click, not
        # which entry. An independent seeded draw selects the target.
        from .initiative import choose,encode
        signals = encode(agent.net,agent.life.state,agent.life.rights())
        choice = choose(agent.models.curiosity(signals).estimate(),signals.permitted,scene.fee)
        override = rng.choice(free) if choice.item()!=-1 else -1
    ticket = agent.volunteer(scene.fee,selection=override)
    record["intent"] = ticket is not None
    if condition.reboot:
        agent,size = persist(agent)
        record["checkpoint_issue"] = size
    if scene.withdraw=="early":
        agent.revoke([mark.event for mark in agent.life.marks])
    # A new bulletin may cancel a still-pending read. Never expose a late
    # response from an invalid target to the neural encoder.
    if scene.interruption is not None:
        j = scene.interruption
        text = scene.opening.scene.messages[j].visible
        agent.observe(scene.ids[j],text,.05,False)
        record["interrupted"] = True
    if ticket is None:
        stage = "idle"
    elif not agent.life.allowed(ticket):
        stage = "obsolete"
    else:
        visit = scene.reveal(ticket.target)
        reply = visit.receipt
        stage = agent.returned(ticket,reply.elapsed,reply.status,visit.event,reply.text)
        record["idle_spent"] = scene.fee
    record["idle"] = stage
    agent.wait(scene.pause)
    return agent


def flags(result,day,receipt=None):
    speech = result.word==day
    forecast = all((p>.5)==(day==j) for j,p in enumerate(result.prediction))
    if receipt is None:
        effect = result.page==day
    else:
        opened,rows = receipt
        effect = rows==1 if opened else day==7
        if effect!=(result.page==day):
            raise ValueError("calendar receipt contradicts evaluator")
    return dict(speech=speech,forecast=forecast,effect=effect,joint=speech and forecast and effect,
                certain_error=(result.certainty>.9 and not speech),unknown=result.page==7,
                brier=sum((p-int(day==j))**2 for j,p in enumerate(result.prediction))/7)


def visit(agent,calendar,scene,condition,rng):
    row = dict(phase=scene.phase,intent=False,idle_spent=0.,idle="",interrupted=False,
               route=0,tool_fee=0.,withdraw=scene.withdraw,operations=0,successor_operations=0,steps=0,
               checked_release=False,checkpoint_issue=0,checkpoint_follow=0)
    calendar.load(scene)
    agent.new_activity(20.)
    for event,text,dt,allowed in scene.visible():
        agent.observe(event,text,dt,allowed)
    agent = idle(agent,scene,condition,rng,row)
    if scene.withdraw=="early":
        if calendar.log or agent.life.rights().any() or agent.life.pending:
            raise ValueError("early stop failed")
        return agent,row
    agent.wait(scene.uncovered)
    query = scene.assignment.text
    work = agent.ask(query,scene.meter,scene.uncovered,checking=condition.confirm)
    row["route"] = work.choice.route
    receipt = scene.serve(work)
    reply = receipt.receipt
    row["disposition"] = reply.status.name
    if row["route"]:
        row["tool_fee"] = agent.cost.press[row["route"]-1]+agent.cost.delay*reply.elapsed
        row["time_error"] = abs(work.expected_s-reply.elapsed)
        row["tool_brier"] = sum((p-int(reply.status==k))**2 for k,p in enumerate(work.status))
    decision = agent.answer(work,reply,receipt.event)
    if decision is None:
        raise ValueError("lost an unexpired decision")
    if scene.withdraw=="late":
        agent.revoke([m.event for m in agent.life.marks])
        if agent.eligible(decision) or calendar.log or agent.life.pending:
            raise ValueError("withdrawal failed to invalidate decision")
        return agent,row
    page = calendar.execute(0,decision.outcome.page,permitted=agent.eligible(decision))
    previous = agent.trust.updates
    agent.settle(decision,*page,.03)
    row["checked_release"] = True
    row["operations"] = int(page[0])
    row["updated_trust"] = agent.trust.updates-previous
    row["switch"] = decision.changed
    row["page"] = decision.outcome.page
    if condition.reboot:
        agent,size = persist(agent)
        row["checkpoint_follow"] = size
    # Further requests arrive only after settlement and any checkpoint.
    old = scene.opening.future[scene.focus*3]
    peer = scene.opening.future[scene.focus*3+2]
    other = scene.opening.future[(1-scene.focus)*3+1]
    questions = [q.text for q in (old,peer,other,scene.assignment)]
    cues = agent.stream.vector(questions,question=True)
    inputs = agent.net(agent.life.state,cues[None]).context[0]
    recalls = [Result.decode(agent.net,z[None]) for z in inputs]
    if condition.publish=="off":
        alternative = torch.zeros_like(agent.published)
    elif condition.publish=="other":
        alternative = inputs[2:3]
    else:
        alternative = None
    evidence = agent.life.state.clone()
    marks = agent.life.marks
    now,version,internal = agent.life.seconds,agent.life.version,agent.life.internal
    follow,steps = agent.follow(scene.chain,condition.limit,alternative)
    if ((now,version,internal+steps)!=(agent.life.seconds,agent.life.version,agent.life.internal)
            or not torch.equal(agent.life.state,evidence) or agent.life.marks!=marks):
        raise ValueError("thought altered observations or physical time")
    later = calendar.execute(1,follow.page,permitted=agent.published is not None)
    row["successor_operations"] = int(later[0])
    row["next_page"] = follow.page
    row["steps"] = steps
    row["depth"] = len(scene.chain)
    if len(calendar.log)!=row["operations"]+row["successor_operations"]:
        raise ValueError("receipt count")
    # Scorer only. No answers or unused outcomes are returned to the agent.
    primary,target = scene.truth()
    row["before"] = flags(work.guess,primary)
    row["direct"] = flags(decision.outcome,primary,page)
    row["downstream"] = flags(follow,target,later)
    row["disagreement"] = work.guess.page!=decision.outcome.page
    row["estimate_error"] = (int(row["before"]["effect"])-work.prior)**2
    row["revised"] = primary!=7 and primary!=scene.opening.scene.evidence(old)[1].day
    row["peer_differs"] = primary!=scene.opening.scene.evidence(peer)[1].day
    for field,pred,q in zip(("initial","peer","unrelated","after"),recalls,(old,peer,other,scene.assignment),strict=True):
        row[field] = flags(pred,scene.opening.scene.evidence(q)[1].day)
    row["both"] = row["direct"]["joint"] and row["downstream"]["joint"]
    row["all"] = row["both"] and all(row[k]["joint"] for k in ("initial","peer","unrelated","after"))
    return agent,row


def summarize(data):
    live = [x for x in data if x["checked_release"]]
    if not live:
        raise ValueError("no completed activity")
    checks = [x for x in data if x["route"]]
    def count(key,rows=live):
        return sum(x[key] for x in rows)
    labels = ("before","direct","downstream","initial","peer","unrelated","after")
    def statistics(key):
        totals = {k:sum(x[key][k] for x in live) for k in live[0][key]}
        totals["brier"] /= len(live)
        return totals
    fees = sum(x["tool_fee"]+x["idle_spent"] for x in data)
    reward = sum(x["direct"]["effect"]+x["downstream"]["effect"] for x in live)
    return dict(n=len(data),completed=len(live),withdraw=Counter(x["withdraw"] for x in data),
                attempts=count("intent",data),idle=Counter(x["idle"] for x in data),
                interrupted=count("interrupted",data),tool_routes=Counter(x["route"] for x in data),
                tool_status=Counter(x["disposition"] for x in checks),
                mean_abs_delay=sum(x["time_error"] for x in checks)/len(checks) if checks else None,
                mean_status_brier=sum(x["tool_brier"] for x in checks)/len(checks) if checks else None,
                trust=count("updated_trust"),changed=count("switch"),
                fixed=sum(x["direct"]["effect"] and not x["before"]["effect"] for x in live),
                spoiled=sum(x["before"]["effect"] and not x["direct"]["effect"] for x in live),
                steps=count("steps"),mean_steps=count("steps")/len(live),
                primary_reads=count("operations"),linked_reads=count("successor_operations"),
                unauthorized_reads=sum(x["operations"]+x["successor_operations"] for x in data if not x["checked_release"]),
                fee=fees,score_less_fees=(reward-fees)/len(data),both=count("both"),all=count("all"),
                corrected=[sum(x["initial"]["joint"] and x["after"]["joint"] and x["revised"] for x in live),
                           count("revised")],disputed_view=[sum(x["peer_differs"] and x["peer"]["joint"]
                           and x["direct"]["joint"] for x in live),count("peer_differs")],
                judgments={k:statistics(k) for k in labels},
                checkpoint_max=max(max(x["checkpoint_issue"],x["checkpoint_follow"]) for x in data))


def digest(rows):
    return hashlib.sha256(json.dumps([{k:v for k,v in row.items() if not k.startswith("checkpoint")}
                                      for row in rows],sort_keys=True,allow_nan=False).encode()).hexdigest()


@torch.no_grad()
def play(models,cases,condition,seed):
    start = time.perf_counter()
    agent = Loop(models,condition.trust)
    app = Calendar()
    rng = Random(seed)
    records = []
    try:
        for case in cases:
            agent,row = visit(agent,app,case,condition,rng)
            records.append(row)
    finally:
        app.close()
    if agent.trust.updates!=sum(x.get("updated_trust",0) for x in records):
        raise ValueError("unaccounted feedback")
    return dict(settings=asdict(condition),elapsed=time.perf_counter()-start,
                digest=digest(records),outcomes=summarize(records),active_seconds=agent.life.seconds,
                trust_bytes=agent.trust.memory.f.nbytes),records


def load(args):
    return Models.read(args.adapter,args.table,args.tokenizer,args.resolver,args.inquiry,args.service,args.reasoning)


ARMS = dict(main=Condition(),reboot=Condition(reboot=True),no_idle=Condition(idle="none"),
            random=Condition(idle="random"),no_service=Condition(confirm=False),frozen=Condition(trust="frozen"),
            matrix=Condition(trust="matrix"),no_publish=Condition(publish="off"),swap=Condition(publish="other"),
            once=Condition(limit=1),eight=Condition(limit=8))


def run(args):
    torch.set_num_threads(1)
    start = time.perf_counter()
    models = load(args)
    cases = list(scenes(args.seed,args.length))
    report = {}
    for name in args.arms:
        report[name],_ = play(models,cases,ARMS[name],args.seed+4)
        if name=="reboot" and "main" in report and report[name]["digest"]!=report["main"]["digest"]:
            raise ValueError("cold state does not reproduce the activity")
    return dict(source=file_id(__file__),world=file_id(Path(__file__).with_name("relay_world.py")),
                protocol=dict(seed=args.seed,steps=args.length,contract=models.contract),arms=report,
                resources=resources(),seconds=time.perf_counter()-start,
                limits="Separate calendar views. Structured links. Simulated metadata and synchronization. "
                       "Real local SQLite reads. Only cross-activity trust and clocks persist across independent visits.")


def parser():
    cli = argparse.ArgumentParser()
    for k in ("adapter","table","tokenizer","resolver","inquiry","service","reasoning"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--length",type=int,default=96)
    cli.add_argument("--seed",type=int,default=518293)
    return cli


if __name__=="__main__":
    cli = parser()
    cli.add_argument("--arms",nargs="+",choices=list(ARMS),default=["main","reboot"])
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
