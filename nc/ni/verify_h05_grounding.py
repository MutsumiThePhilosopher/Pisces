"""Independent physical scoring and audit of the frozen-key action intervention."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from h05_open_learning_core import FEATURES,WIDTH,load_core
from h05_open_learning_stream import encode_arrays
from h05_paired_core import load_core as load_paired
from h05_prompt_routing import key
from h05_prompt_routing_core import BANK,KEY,split
from h05_paired_protocol import old_records
from codec import digest as numeric_digest
import h05_grounding_protocol as p
from h05_grounding_protocol import native,prior
from h05_grounding_run import init_group,live_state,locked,model_arm,modes,pick,world
import h05_observable_native as old_native
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint
from verify_h05_prompt_routing import bank_feedback,choose_slot
from verify_h05_paired import checked_binding,verify_source
from verify_h05_single_class import interval

METRICS=("complete","calls","probes","first_write","failed_writes","collateral")


def inspect(e,m):
    return old_native.independent(m) if e.stage=="retention" else native.independent(m)


def grade(e,m,start,end):
    if e.stage=="retention":
        return old_native.independent_result(m,start,end)
    preserved=end["contents"]==start["contents"] and end["neighbor"]==start["neighbor"]
    return dict(success=bool(preserved and end["encoded"]!=start["encoded"]),collateral=not preserved)


def check_numeric(model,state,fixture,cards,cue,items,stamp,counts):
    frame=p.write_packet(fixture,cards,cue,items)
    final,_=bank_feedback(model,state,"prototype",frame.reshape(-1,FEATURES+2),dict(prompt=cue),stamp)
    np.testing.assert_array_equal(state["keys"],final["keys"])
    counts.update(restore=1,feedback=1)
    return final


def confirm_cues(model,cases,data,state,counts,wire,lanes):
    if len(cases)!=len(data):
        raise ValueError("paired cue support count changed")
    for f,row in zip(cases,data,strict=True):
        given=row["pair"]
        with native.world(f) as m:
            before=native.independent(m)
            familiar=m.act(native.ANCHOR)
            raw=m.act(native.RAW)
            after=native.independent(m)
            if before!=after or given!=dict(fixture=asdict(f),anchor=familiar,raw=raw,state=after):
                raise ValueError("paired native observation did not replay")
            wire.update(m.cost)
        a,b=familiar["observation"],raw["observation"]
        if a!=("on" if before["encoded"] else "off") or b!=native.MEDIA[f.surface][int(before["encoded"])]:
            raise ValueError("paired formats do not agree with independent media inspection")
        for dest,want in (("frozen",row["state"]),("wrong",row["wrong"])):
            state[dest],lane=checked_binding(model,state[dest],a,b,want)
            counts.update(restore=1,feedback=1)
            lanes[f.surface+f"/cue_slot_{lane}"]+=1
        state["token"].link(a,b)


def confirm_train(model,state,event,seed,record,opts,positions,counts,wire,lanes):
    with native.world(event.fixture) as m:
        start=native.independent(m)
        anchor=m.act(native.ANCHOR)
        raw=m.act(native.RAW)
        if native.independent(m)!=start or anchor!=record["anchor"] or raw!=record["raw"]:
            raise ValueError("genuine observation before practice changed")
        wire[event.panel+"/practice-probe"].update(m.cost)
    outcomes=[]
    items=record["attempts"]
    for action,expected in zip(native.MUTATIONS,items,strict=True):
        with native.world(event.fixture) as m:
            a=native.independent(m)
            observed=m.act(action)
            b=native.independent(m)
            result=grade(event,m,a,b)
            position=positions.index(action)
            if expected!=dict(position=position,initial=a,result=observed,final=b,score=result):
                raise ValueError("grounding action did not match independent native replay")
            outcomes.append(dict(position=position,success=result["success"]))
            wire[event.panel+"/practice-write"].update(m.cost)
    if len(outcomes)!=3 or sum(int(x["success"]) for x in outcomes)!=1:
        raise ValueError("training sample is not a native mixed-outcome slate")
    cue=raw["observation"]
    if set(record["updates"])!=set(p.LEARNERS):
        raise ValueError("unregistered action learner receipt")
    for arm in p.LEARNERS:
        destination="wrong" if arm=="wrong-history" else arm
        if arm=="permuted":
            shift=1+int(p.cli.token_hash(f"{seed}/{event.root}/{event.fixture.token}/permutation")%2)
            evidence=[dict(position=outcomes[j]["position"],success=outcomes[(j+shift)%3]["success"]) for j in range(3)]
        else:
            evidence=outcomes
        state[destination]=check_numeric(model,state[destination],event.fixture,opts,cue,evidence,
                                         record["updates"][arm],counts)
    item,packet=p.contextual(event.fixture,opts,cue)
    state["token"].feed(cue,opts,outcomes)
    for name in ("literal","linear"):
        state[name].feedback(item,opts,packet,[dict(index=x["position"],success=x["success"]) for x in outcomes])
    head=p.base_packet(event.fixture,opts,cue)[-1]
    reference=p.base_packet(event.fixture,opts,anchor["observation"])[-1]
    agree=choose_slot("prototype",state["grounded"],head,False)==choose_slot("prototype",state["grounded"],reference,False)
    lanes[event.panel+"/training_cues"]+=1
    lanes[event.panel+"/training_cues_agree"]+=int(agree)


def verify_rank(model,state,peer,e,opts,cue,receipt,counts):
    arm=model_arm(e)
    if arm in ("literal","linear","lexical"):
        itm,packet=p.contextual(e.fixture,opts,cue)
        vals=state[arm].score(itm,opts,packet) if arm!="lexical" else packet[:len(opts),-2].astype(float).tolist()
    elif arm=="token":
        vals=state[arm].score(cue,opts)
    else:
        current=live_state(state,peer,arm)
        q=p.base_packet(e.fixture,opts,cue)
        q[:,-2]=0
        slot=choose_slot("prototype",current,q[-1],False)
        span=slice(slot*BANK,(slot+1)*BANK)
        vals=forward(q[:len(opts),:FEATURES],model)[:,span]@current["fast"][slot]
        if receipt["state"]!=checkpoint(current) or receipt["query"]!=numeric_digest(encode_arrays(dict(query=q.ravel()),WIDTH*4)):
            raise ValueError("score frame or numeric state identity changed")
        counts.update(restore=1,read=1)
    np.testing.assert_allclose(vals,receipt["scores"],atol=8.e-7,rtol=1.e-6)
    if prior.order(vals)!=receipt["order"]:
        raise ValueError("prospective rank failed independent replay")


def confirm_episode(model,states,peer,event,opts,positions,data,forecasts,cfg,counts,wire,lanes):
    k=f"{event.panel}/{event.stage}/{event.arm}"
    armed=[]
    with world(event) as m:
        start=inspect(event,m)
        if start!=data["initial"]:
            raise ValueError("physical fixture differs from prospective plan")
        forced=None
        if event.stage not in ("self-practice","autonomy"):
            act=native.ANCHOR if event.stage=="retention" or event.arm=="familiar-cue" else native.RAW
            forced=m.act(act)
            if inspect(event,m)!=start:
                raise ValueError("read modified an immutable starting object")
        if forced!=data["forced"]:
            raise ValueError("paid observation differs")
        cue=(("on" if forced["cue"] else "off") if event.stage=="retention" else
             "" if event.arm=="masked-cue" else forced["observation"]) if forced else ""
        if event.stage=="heldout" and event.arm=="grounded":
            half=1 if start["encoded"] else 0
            x=np.zeros(FEATURES+2,np.float32)
            x[:KEY]=key("on" if half else "off")
            observed=p.base_packet(event.fixture,opts,cue)[-1]
            s=states["grounded"]
            lanes[event.panel+"/heldout_cues"]+=1
            lanes[event.panel+"/heldout_cues_agree"]+=int(choose_slot("prototype",s,observed,False)==
                                                        choose_slot("prototype",s,x,False))
        cap=cfg["self_budget"] if event.stage=="self-practice" else cfg["auto_budget"] if forced is None else cfg["forced_budget"]-1
        if not 0<len(data["moves"])<=cap:
            raise ValueError("actual operation trajectory exceeded cap")
        used=set()
        first,probes,misses=None,int(forced is not None),0
        for j,row in enumerate(data["moves"]):
            line=next(forecasts)
            f=json.loads(line)
            if hashlib.sha256(line.rstrip(b"\n")).hexdigest()!=row["decision"] or any(
                    f[n]!=v for n,v in (p.event_id(event)|dict(turn=j,cue=cue)).items()):
                raise ValueError("decision ledger does not match timed choice")
            iterator=iter(f["ranks"])
            def look():
                result=next(iterator)
                verify_rank(model,states,peer,event,opts,cue,result,counts)
                return result
            selected=pick(event,positions,used,look)
            if selected!=row["position"] or selected!=f["position"] or next(iterator,None) is not None:
                raise ValueError("choice violated locked ranking rule")
            observed=m.act(positions[selected])
            final=inspect(event,m)
            score=grade(event,m,start,final)
            old=cue
            if observed["action"]==native.RAW:
                cue=observed["observation"]
                probes+=1
            elif observed["action"] in native.MUTATIONS:
                first=score["success"] if first is None else first
                misses+=int(not score["success"])
                if event.stage=="self-practice" and cue:
                    armed.append(dict(position=selected,success=score["success"]))
            if (observed!=row["result"] or score!=row["score"] or old!=row["visible_before"] or cue!=row["visible_after"]
                    or (score["success"] and j+1!=len(data["moves"]))):
                raise ValueError("independent real action or stopping differs")
            used.add(selected)
        if final!=data["final"] or (not score["success"] and len(data["moves"])!=cap):
            raise ValueError("wrong final object or truncated physical trace")
        if armed:
            if data["update"] is None:
                raise ValueError("missing actual self-selected feedback")
            states["self-learned"]=check_numeric(model,states["self-learned"],event.fixture,opts,cue,armed,data["update"],counts)
        elif data["update"] is not None:
            raise ValueError("unobserved or evaluation outcomes entered persistent state")
        wire[k].update(m.cost)
    return dict(complete=int(score["success"]),calls=len(data["moves"])+int(forced is not None),
                probes=probes,first_write=int(bool(first)),failed_writes=misses,collateral=int(score["collateral"]))


def collect(cfg,seed,ori,support,matches,forecasts,traces):
    inherited,historical=old_records()
    model=load_paired(prior.MODEL)
    base=split(load_core(prior.MODEL).initialize())
    counts=Counter(restore=0,read=0,feedback=0)
    wire,lanes=defaultdict(Counter),Counter()
    samples=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    settled=[]
    with old_native.runtime(wire["archived-schema-setup"]) as schema:
        for root in range(cfg["roots"]):
            source=next(ori)
            if source["root"]!=root:
                raise ValueError("source identity changed")
            initial=verify_source(schema,model,base,inherited[root],source["proof"],counts,wire)
            states={surface:modes(initial) for surface in native.SURFACES}
            for surface,visit,fixtures in p.cues(seed,root,cfg):
                current=next(support)
                if (current["root"],current["surface"],current["visit"])!=(root,surface,visit):
                    raise ValueError("paired target instances reordered")
                confirm_cues(model,fixtures,current["records"],states[surface],counts,wire,lanes)
            for g in states.values():
                init_group(g,g["frozen"],g["wrong"])
            for e in p.practice(seed,root,cfg):
                pos=p.positions(seed,e)
                current=next(matches)
                if (any(current[k]!=value for k,value in p.event_id(e).items())
                        or current["fixture"]!=asdict(e.fixture) or current["positions"]!=pos):
                    raise ValueError("matched practice plan differs")
                confirm_train(model,states[e.panel],e,seed,current["data"],p.cards(e,pos),pos,counts,wire,lanes)
            for e in p.schedule(seed,root,cfg,historical):
                current=next(traces)
                ident=p.event_id(e)
                pos=(historical[root,e.fixture.enabled]["positions"] if e.stage=="retention" else p.positions(seed,e))
                if any(current[k]!=v for k,v in ident.items()) or current["fixture"]!=asdict(e.fixture) or current["positions"]!=pos:
                    raise ValueError("held-out object or public candidate order changed")
                peer=next(x for x in native.SURFACES if x!=e.panel)
                outcome=confirm_episode(model,states[e.panel],states[peer],e,p.cards(e,pos),pos,current["data"],
                                        forecasts,cfg,counts,wire,lanes)
                settled.append(ident|dict(metrics=outcome))
                if e.stage!="self-practice":
                    samples[f"{e.panel}/{e.stage}"][e.arm][root].append([outcome[n] for n in METRICS])
    if any(next(it,None) is not None for it in (ori,support,matches,forecasts,traces)):
        raise ValueError("unscored unexpected evidence")
    return samples,settled,counts,wire,lanes


def summary(cfg,samples):
    n=cfg["roots"]
    rng=np.random.default_rng(892663).integers(n,size=(8000,n))
    scores,deltas,gates={},{},{}
    for name,out in samples.items():
        data={a:np.asarray([np.mean(results[i],axis=0) for i in range(n)]) for a,results in out.items()}
        scores[name]={a:dict(zip(METRICS,map(float,v.mean(axis=0)),strict=True)) for a,v in data.items()}
        control="self-probe" if name.endswith("/autonomy") else "grounded"
        d={a:{m:interval(data[control][:,j]-v[:,j],rng) for j,m in enumerate(METRICS)} for a,v in data.items()}
        deltas[name]=d
        if name.endswith("/heldout"):
            highest=max(p.BASELINES,key=lambda a:scores[name][a]["complete"])
            gates[name]=dict(
                learned=all(d[a]["complete"]["delta"]>=.10 and d[a]["complete"]["ci95"][0]>0
                            for a in ("frozen","permuted","empty-action")),
                comparable_simple=d[highest]["complete"]["ci95"][0]>=-.05,best_simple=highest,
                peer_gain=interval(data["peer"][:,0]-data["frozen"][:,0],rng))
        elif name.endswith("/retention"):
            gates[name]=dict(qualified=scores[name]["frozen"]["complete"]>=.5,
                             kept=d["frozen"]["complete"]["ci95"][0]>=-.05)
        elif name.endswith("/autonomy"):
            best=max(("fixed-retry","token-probe"),key=lambda a:(scores[name][a]["complete"],-scores[name][a]["calls"]))
            gates[name]=dict(gain=d["frozen-probe"]["complete"]["delta"]>=.10 and d["frozen-probe"]["complete"]["ci95"][0]>0,
                simple=d[best]["complete"]["ci95"][0]>=-.05,cost=d[best]["calls"]["ci95"][1]<=.10 and
                any(d[best][m]["ci95"][1]<0 for m in ("calls","failed_writes","collateral")),strongest=best)
    return scores,deltas,gates


def main(out,secret):
    seal=locked(out,secret)
    commitment=json.loads((out/"trajectory-lock.json").read_text())
    if not seal["closed_ns"]<commitment["started_ns"]<commitment["closed_ns"]<time.time_ns() or any(
            digest(out/n)!=v for n,v in commitment["files"].items()):
        raise ValueError("prospective ledger has been altered")
    started,cpu=time.monotonic_ns(),time.process_time_ns()
    cfg=p.config()
    with (out/"decisions.jsonl").open("rb") as forecasts:
        result,settled,counts,wire,lanes=collect(cfg,int(secret.read_text()),iter(rows(out/"origins.jsonl.gz")),
            iter(rows(out/"support.jsonl.gz")),iter(rows(out/"practice.jsonl.gz")),iter(forecasts),
            iter(rows(out/"trajectories.jsonl.gz")))
    worker=json.loads((out/"closed.json").read_text())
    spec=worker["policy"]
    policy=spec["policy"]
    if (worker["counts"]!=counts or worker["violations"] or spec["state_bytes"]!=1024
            or spec["model_sha256"]!=digest(prior.MODEL) or policy["fds"]!=[0,1,2]
            or policy["network_after_seal"] or policy["open_files_after_seal"] or not policy["tsync"]
            or any(spec["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
        raise ValueError("sealed worker and independent replay disagree")
    panels,paired,gates=summary(cfg,result)
    gz_write(out/"native-readback.jsonl.gz",settled)
    save(out/"verified.json",dict(roots=cfg["roots"],world_episodes=len(settled),
        policy_calls=sum(x["metrics"]["calls"] for x in settled),panels=panels,paired=paired,gates=gates,
        route_agreement=lanes,numeric=counts,PS_06_08_09="NOT_RUN",real_seven_day="NOT_RUN",formal_identity="NOT_RUN"))
    save(out/"verification-resources.json",dict(parent_cpu_ns=time.process_time_ns()-cpu,
                                               wall_ns=time.monotonic_ns()-started,native=wire))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    main(args.out,args.seed)
