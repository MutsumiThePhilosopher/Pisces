"""Independently replay numeric routing and settle real software outcomes."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_prompt_routing as study
from h05_prompt_routing import app,cli,prior,item
from h05_prompt_routing_core import BANK,KEY,RULES,split,select,load_core
from h05_open_learning_core import FEATURES,WIDTH
from h05_open_learning_stream import canonical,encode_arrays
from codec import digest as numeric_digest
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint
from verify_h05_relative_feedback import accuracy,count_io,reference_update,verify_scores
from verify_h05_sparse_revision import actual
from verify_h05_observed_pair import revision_update
import h05_observed_pair_core as old

MEASURE=("first","within_three","failed_calls")


def choose_slot(mode,state,head,write):
    key=head[:KEY]
    if mode=="oracle":
        return max(0,int(head[KEY])-1)
    if mode=="hash":
        return int(float(key@np.linspace(-1.,1.,KEY,dtype=np.float32))>0)
    maps=state["keys"]
    used=np.linalg.norm(maps,axis=1)>0
    similarities=np.where(used,maps@key,-2)
    if write and max(similarities)<.72:
        for i,occupied in enumerate(used):
            if not occupied:
                return i
    return sorted(range(len(similarities)),key=lambda i:(-float(similarities[i]),i))[0]


def verify_bank_read(model,state,arm,item,opts,packet,record):
    q=packet.copy()
    q[:,-2]=0
    study.header(q[-1],item,arm)
    route=choose_slot(arm,state,q[-1],False)
    part=slice(route*BANK,(route+1)*BANK)
    logits=forward(q[:len(opts),:FEATURES],model)[:,part]@state["fast"][route]
    np.testing.assert_allclose(logits,record["scores"],atol=8.e-7,rtol=1.e-6)
    if (record["state"]!=checkpoint(state) or record["query"]!=numeric_digest(encode_arrays(dict(query=q.ravel()),WIDTH*4))
            or record["order"]!=prior.order(logits)):
        raise ValueError("routed readout decision changed")
    practice=study.sparse.item(12,0,item["app"],item["case"],0,False)["prompt"]
    goal=dict(item,prompt=practice)
    study.header(q[-1],goal,arm)
    matched=route==choose_slot(arm,state,q[-1],False)
    return route,matched


def bank_feedback(model,state,arm,slate,task,identity):
    q=slate.copy()
    study.header(q[-1],task,arm)
    slot=choose_slot(arm,state,q[-1],True)
    expected={n:a.copy() for n,a in state.items()}
    if arm=="prototype" and not np.any(expected["keys"][slot]):
        expected["keys"][slot]=q[-1,:KEY]
    p=q[:-1][q[:-1,-1]==2,:FEATURES]
    n=q[:-1][q[:-1,-1]==1,:FEATURES]
    w=expected["fast"][slot]
    trace=expected["trace"][slot]
    if len(p) and len(n):
        part=slice(slot*BANK,(slot+1)*BANK)
        def best(values):
            h=forward(values,model)[:,part]
            idx=sorted(range(len(h)),key=lambda i:(-float(h[i]@w),i))[0]
            return h[idx]
        d=best(p)-best(n)
        length=np.linalg.norm(d)
        if length>1.e-6 and d@w<0:
            u=d/length
            w[:]=np.clip(w-(w@u)*u,-2,2)
        g=d/max(.04,float(length))
        trace[:]=.97*trace+np.mean(np.square(g).reshape(KEY,2),axis=1)
        residual=1/(1+np.exp(np.clip(g@w,-12,12)))
        w[:]=np.clip(w*.996+(.43*residual)*g/np.sqrt(.08+np.repeat(trace,2)),-2.,2.)
    else:
        w*=.996
        trace*=.97
    after=model.feedback(state,q.ravel())
    for n,value in expected.items():
        np.testing.assert_allclose(after[n],value,atol=1.4e-6,rtol=1.2e-6)
        np.testing.assert_array_equal(after[n][1-slot],state[n][1-slot])
    if checkpoint(after)!=identity:
        raise ValueError("routed feedback did not match sealed fast state")
    return after,slot


def summarize(cfg,measure):
    draw=np.random.default_rng(648391).integers(cfg["sources"],size=(5000,cfg["sources"]))
    panels={}
    for tag,arms in measure.items():
        data={a:np.asarray([np.mean(w[i],axis=0) for i in range(cfg["sources"])]) for a,w in arms.items()}
        ref=data[cfg["primary"]]
        output={}
        for a,x in data.items():
            y=(ref-x)*[1,1,-1]
            lo,hi=np.quantile(y[draw].mean(axis=1),[.025,.975],axis=0)
            output[a]={name:dict(mean=float(x[:,i].mean()),gain=float(y[:,i].mean()),ci95=[float(lo[i]),float(hi[i])])
                       for i,name in enumerate(MEASURE)}
        panels[tag]=output
    gates={}
    finish=max(cfg["test_steps"])
    for surface in cfg["surfaces"]:
        old=panels[f"{surface}/new/anchor/heldout/{finish}"]["dense"]["first"]
        new=panels[f"{surface}/new/change/heldout/{finish}"]
        strongest=max(study.SIMPLE,key=lambda a:new[a]["first"]["mean"])
        gates[surface]=dict(retention="PASS" if old["gain"]>=.10 and old["ci95"][0]>0 else "FAIL",
             revision="PASS" if new["dense"]["first"]["ci95"][0]>=-.05 else "FAIL",simple="PASS"
             if new[strongest]["first"]["ci95"][0]>=-.05 else "FAIL",strongest_simple=strongest)
    return panels,gates


def verify(out,secret):
    cfg=study.config()
    original=study.locked(out,secret)
    lock=json.loads((out/"forecast-lock.json").read_text())
    if (not original["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns()
            or any(digest(out/n)!=h for n,h in lock["files"].items())):
        raise ValueError("native scoring preceded forecast freeze")
    start,cpu=time.monotonic(),time.process_time()
    seed=int(secret.read_text())
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    sr,pr,fr=(iter(rows(out/n)) for n in ("source.jsonl.gz","experience.jsonl.gz","forecasts.jsonl.gz"))
    old.select("mean-carry")
    reference=old.load_core(prior.MODEL)
    old.select("top-project")
    dense=old.load_core(prior.MODEL)
    bank={}
    for a in RULES:
        select(a)
        bank[a]=load_core(prior.MODEL)
    wire={a:Counter(read=0,feedback=0,restore=0) for a in (*RULES,"dense","source")}
    io=defaultdict(Counter)
    routing=defaultdict(Counter)
    measures=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    outcomes=[]
    with app.runtime() as (db,catalog):
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            historical=next(sr)
            if historical["source"]!=source or record["world"]!=source:
                raise ValueError("inherited source order changed")
            initial=reference.initialize()
            old_state=initial
            base=prior.Simpler()
            wire["source"]["restore"]+=1
            for i,h in enumerate(historical["states"]):
                group=record["history"][i*4:i*4+4]
                q=group[0]["item"]
                opts,p=cli.positions(q,old_catalog)
                old_state=reference_update(reference,old_state,prior.observed_slate(p,group),h)
                wire["source"]["feedback"]+=1
                base.feedback(q,opts,p,group)

            def acquire(world,surface,phase,n,kind,convention,arms,states,controls):
                q=item(seed,world,surface,kind,n,False,phase)
                row=next(pr)
                if (row["world"],row["phase"],row["turn"],row["stage"],row["item"],row["convention"])!=(
                     world,phase,n,kind,q,convention):
                    raise ValueError("routed exposure differs")
                options,packet=cli.positions(q,catalog)
                verify_scores(dense,states["dense"],options,packet,row["proposal"])
                wire["dense"]["read"]+=1
                wire["dense"]["restore"]+=1
                ids=study.sparse.probes(cfg,seed,world,q,phase,n,row["proposal"]["order"][0],len(options))
                observed=[actual(db,q,options,i,convention) for i in ids]
                if observed!=row["records"] or set(arms)!=set(row["states"]) or len(set(ids))!=cfg["actions_per_round"]:
                    raise ValueError("native observations did not match the shared probe budget")
                numerical=prior.observed_slate(packet,observed)
                for a in arms:
                    worker=a if a in RULES else "dense"
                    if a in RULES:
                        states[a],slot=bank_feedback(bank[a],states[a],a,numerical.reshape(packet.shape),q,row["states"][a])
                        routing[f"write/{surface}/{phase}/{kind}/{a}"][f"slot_{slot}"]+=1
                    else:
                        states[a],_,_,_=revision_update(dense,reference,states[a],numerical,row["states"][a])
                    wire[worker]["restore"]+=1
                    wire[worker]["feedback"]+=1
                controls.feedback(q,options,packet,observed)
                for e in observed:
                    count_io(io[f"experience/{surface}/{phase}/{kind}"],q,e)

            def test(world,surface,phase,n,kind,mode,wording,q,states,controls):
                f=next(fr)
                if ((f["world"],f["source"],f["surface"],f["phase"],f["step"],f["case"],f["wording"],
                     f["item"],f["convention"])!=(world,source,surface,phase,n,kind,wording,q,mode)
                        or set(f["plans"])!=set(cfg["arms"])):
                    raise ValueError("native evaluation identity changed")
                options,packet=cli.positions(q,catalog)
                native=[actual(db,q,options,i,mode) for i in range(len(options))]
                tag=f"{surface}/{phase}/{kind}/{wording}/{n}"
                for a,proof in f["plans"].items():
                    if a in RULES:
                        slot,match=verify_bank_read(bank[a],states[a],a,q,options,packet,proof)
                        bucket=routing[f"read/{tag}/{a}"]
                        bucket[f"slot_{slot}"]+=1
                        bucket["same_as_practice_route"]+=match
                        bucket["two_occupied_keys"]+=int(np.count_nonzero(np.linalg.norm(states[a]["keys"],axis=1))==2)
                        wire[a]["read"]+=1
                        wire[a]["restore"]+=1
                    elif a in study.DENSE:
                        verify_scores(dense,states[a],options,packet,proof)
                        wire["dense"]["read"]+=1
                        wire["dense"]["restore"]+=1
                    else:
                        score=controls.score(a,q,options,packet)
                        np.testing.assert_allclose(proof["scores"],score,atol=8.e-7,rtol=1.e-6)
                        if prior.order(score)!=proof["order"]:
                            raise ValueError("simple arm action ranking changed")
                    value=accuracy(proof["order"],native)
                    measures[tag][a][source].append(value)
                    for i in proof["order"][:value[1]+value[2]]:
                        count_io(io[f"logical/{tag}/{a}"],q,native[i])
                for e in native:
                    count_io(io[f"native/{surface}/{phase}/{kind}"],q,e)
                outcomes.append(dict(world=world,surface=surface,phase=phase,step=n,item=q,wording=wording,receipts=native))

            for w in range(source,cfg["worlds"],cfg["sources"]):
                for ordinal,surface in enumerate(cfg["surfaces"]):
                    keep=(w//cfg["sources"]+source//2+ordinal)%2
                    before=(source+ordinal)%2
                    c=deepcopy(base)
                    states=dict(dense=old_state,**{a:split(old_state) for a in RULES})
                    for turn in range(cfg["old_rounds"]):
                        acquire(w,surface,"old",turn,"anchor",keep,(*RULES,"dense"),states,c)
                        acquire(w,surface,"old",turn,"change",before,(*RULES,"dense"),states,c)
                    states.update(freeze=states["dense"],**{"switch-reset":initial,"zero":initial})

                    def judge(phase,n):
                        for kind,mode in (("anchor",keep),("change",before if phase=="old" else 1-before)):
                            q=item(seed,w,surface,kind,n,True,phase)
                            practice=dict(q,prompt=item(seed,w,surface,kind,n,False,phase)["prompt"])
                            test(w,surface,phase,n,kind,mode,"heldout",q,states,c)
                            test(w,surface,phase,n,kind,mode,"practice",practice,states,c)

                    judge("old",0)
                    for turn in range(max(cfg["test_steps"])+1):
                        if turn:
                            acquire(w,surface,"new",turn,"change",1-before,(*RULES,"dense","switch-reset"),states,c)
                        if turn in cfg["test_steps"]:
                            judge("new",turn)
    if any(next(i,None) is not None for i in (sr,pr,fr)):
        raise ValueError("unverified chronological records")
    closed=json.loads((out/"closed.json").read_text())
    for a,receipt in closed.items():
        p=receipt["policy"]
        if (receipt["counts"]!=wire[a] or receipt["violations"] or p["state_bytes"]!=1024
                or p["model_sha256"]!=digest(prior.MODEL) or p["policy"]["fds"]!=[0,1,2]
                or p["policy"]["network_after_seal"] or p["policy"]["open_files_after_seal"]
                or not p["policy"]["tsync"] or any(p["probes"][k]["errno"]!=1
                for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("prompt-router worker boundary violated")
    panels,gates=summarize(cfg,measures)
    gz_write(out/"native-settlement.jsonl.gz",outcomes)
    save(out/"verified.json",dict(panels=panels,gates=gates,worlds=cfg["worlds"],forecasts=len(outcomes),counts=wire,
        routing=routing,io=io,native_calls=sum(s["calls"] for name,s in io.items() if not name.startswith("logical/")),
        transfer_new_software="NOT_RUN",production="NOT_RUN",seven_day="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"settlement-lock.json",dict(input=digest(out/"forecast-lock.json"),native=digest(out/"native-settlement.jsonl.gz"),
                                        verified=digest(out/"verified.json"),closed_ns=time.time_ns()))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("secret",type=Path)
    a=parser.parse_args()
    verify(a.out,a.secret)
