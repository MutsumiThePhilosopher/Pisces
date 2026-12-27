"""Independent ordered replay, genuine native results, and paired revision scores."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np

import h05_open_learning_cli as cli
import h05_open_learning_python as study
from h05_open_learning_core import FEATURES,STATE_BYTES,WIDTH,load_core
from h05_open_learning_stream import canonical,encode_arrays
from codec import digest as numeric_digest
from ps06_particle_belief import digest,rows,save
from verify_h05_open_learning_cli import forward,readback

METRICS=("first","within_budget","failures","calls")


def check_numbers(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-6,atol=6.e-7)


def checkpoint(state):
    return numeric_digest(encode_arrays(state,STATE_BYTES))


def independent_target(task,choice):
    k=task["task"]
    if task["app"]=="statistics":
        data=task["args"][0]
        n=len(data)
        v=sorted(data)
        if k=="central":
            return v[(n-1+choice)//2]
        if k=="median":
            return (v[(n-1)//2]+v[n//2])/2
        if k=="mode":
            return Counter(data).most_common(1)[0][0]
        return (sum(x*x for x in data)*n-sum(data)**2)/n**2
    a,b=task["args"]
    if k=="gcd":
        x,y=a,b
        while y:
            x,y=y,x%y
        return x
    if k=="lcm":
        return next(x for x in range(max(a,b),a*b+1) if x%a==0 and x%b==0)
    if k=="comb":
        return len(list(combinations(range(a),b)))
    if k=="residual" and not choice:
        return a%b
    d=a%b
    return d-b if 2*d>b else d


def read_native(task,row,options,choice):
    name=options[row["index"]][0]
    if name!=row["name"]:
        raise ValueError("action index references the wrong public function")
    obj=vars(study.MODULES[task["app"]])[name]
    try:
        output=dict(value=obj(*task["args"]),error=None)
    except (TypeError,ValueError,OverflowError,ZeroDivisionError) as error:
        output=dict(value=None,error=error.__class__.__name__)
    if output!=row["result"]:
        raise ValueError("real native Python action changed")
    v=output["value"]
    expected=independent_target(task,choice)
    label=type(v) in (int,float) and abs(v-expected)<=max(1.e-12,1.e-12*max(abs(v),abs(expected)))
    if label!=row["success"]:
        raise ValueError("verified binary outcome changed")
    return label


def scores(model,state,packet,total):
    return np.where(packet[:total,-1],forward(packet[:total,:FEATURES],model)@state["fast"]+packet[:total,-2],-32)


def audit_io(io,task,row,feedback=False):
    io["calls"]+=1
    io["argument_bytes"]+=len(canonical(task["args"]))
    io["call_name_bytes"]+=len(row["name"].encode())
    io["native_result_bytes"]+=len(canonical(row["result"]))
    io["feedback_bytes"]+=int(feedback)


def best_index(logits,index):
    # Decision identity is checked against the independently reconstructed float32 readout.
    if index!=int(np.argmax(logits)):
        raise ValueError("native action not selected by reconstructed model")


def audit_exposure(cfg,catalog,model,w,ident,phase,sweep,convention,state,controls,arm,row,counters):
    expected=study.item(cfg,w,ident,sweep+(0 if phase=="old" else 100),False)
    if (row["item"],row["convention"],row["phase"],row["sweep"],row["arm"])!=(expected,convention,phase,sweep,arm):
        raise ValueError("exposure identity, action schedule or applied convention differs")
    choices,packet=cli.positions(expected,catalog)
    if len(row["events"])!=len(choices):
        raise ValueError("incomplete matched sweep")
    order=np.random.default_rng([cfg["seed"],w,cli.token_hash(ident)%2**32,sweep,int(phase=="new")]).permutation(len(choices))
    counters["restore"]+=1
    for index,event in zip(order,row["events"],strict=True):
        a=event["index"]
        if not packet[a,-1]:
            raise ValueError("a practice candidate was repeated")
        if arm=="autonomous":
            best_index(scores(model,state,packet,len(choices)),a)
            wanted=numeric_digest(encode_arrays(dict(query=packet.ravel()),WIDTH*4))
            if event["query_sha256"]!=wanted or event["proposal_state_sha256"]!=checkpoint(state):
                raise ValueError("sealed autonomous decision identity changed")
            counters["read"]+=1
        elif a!=index:
            raise ValueError("yoked practice evidence no longer matched")
        success=read_native(expected,event,choices,convention)
        features=cli.numeric_event(packet[a],success)
        previous=state
        state=model.feedback(previous,features)
        weight,trace=readback(previous["fast"],previous["trace"],forward(features[:FEATURES],model),features[-2],success)
        check_numbers(state["fast"],weight)
        check_numbers(state["trace"],trace)
        if event["state_sha256"]!=checkpoint(state):
            raise ValueError("sealed learning state differs")
        if controls is not None:
            controls.feedback(expected,choices[a],packet[a],success)
        packet[a,-1]=0
        counters["feedback"]+=1
    return state


def audit_evaluation(cfg,catalog,model,expected,convention,state,controls,arm,row,counters):
    if row["item"]!=expected or row["convention"]!=convention:
        raise ValueError("test instance or contract differs")
    choices,packet=cli.positions(expected,catalog)
    moves=row["moves"]
    successes=[]
    if state is not None:
        counters["restore"]+=1
    for move in moves:
        if state is not None:
            logits=scores(model,state,packet,len(choices))
            wanted=numeric_digest(encode_arrays(dict(query=packet.ravel()),WIDTH*4))
            if move["query_sha256"]!=wanted or move["state_sha256"]!=checkpoint(state):
                raise ValueError("readout used different sealed state or packet")
            counters["read"]+=1
        else:
            logits=controls.score(arm,expected,choices,packet)
            logits[packet[:len(choices),-1]==0]=-32.
        check_numbers(move["scores"],logits)
        i=move["index"]
        best_index(logits,i)
        if not packet[i,-1] or any(successes):
            raise ValueError("test attempted an unavailable action")
        successes.append(read_native(expected,move,choices,convention))
        packet[i,-1]=0
    if not 1<=len(successes)<=cfg["attempt_budget"] or (not any(successes) and len(successes)!=cfg["attempt_budget"]):
        raise ValueError("test budget differs")
    return [successes[0],sum(successes),len(successes)-sum(successes),len(successes)]


def inherited(model,record,catalog,counters):
    source=dict(zero=model.initialize())
    control=cli.Controls()
    for arm in ("history","exchange"):
        state=model.initialize()
        counters["restore"]+=1
        for j,row in enumerate(record[arm]):
            options,packet=cli.positions(row["item"],catalog)
            i=row["index"]
            if options[i][0]!=row["flag"]:
                raise ValueError("inherited action mismatch")
            state=model.feedback(state,cli.numeric_event(packet[i],row["success"]))
            counters["feedback"]+=1
            if arm=="history":
                control.feedback(row["item"],options[i],packet[i],row["success"])
                if j==11:
                    source["frozen"]=state
        source[arm]=state
    for arm,s in source.items():
        for name,value in s.items():
            np.testing.assert_array_equal(value,record["states"][arm][name])
    return source,control


def panel_summary(cfg,data):
    arms=sorted(data)
    values={a:np.asarray(data[a],dtype=float) for a in arms}
    reference=values["history"] if "history" in arms else values["updated"]
    n=len(reference)
    rng=np.random.default_rng(cfg["seed"]+778)
    draw=rng.integers(n,size=(cfg["bootstrap"],n))
    output={}
    for a,v in values.items():
        d=(reference-v)*np.array([1,1,-1,-1])
        bounds=np.quantile(d[draw].mean(axis=1),[.025,.975],axis=0)
        output[a]={m:dict(mean=float(v[:,i].mean()),contrast=float(d[:,i].mean()),ci95=bounds[:,i].tolist())
                   for i,m in enumerate(METRICS)}
    return output


def verify(out):
    clock=time.monotonic(),time.process_time()
    cfg=study.config()
    fixed,receipt=study.locked(out)
    lock=json.loads((out/"execution-lock.json").read_text())
    if not receipt["locked_ns"]<lock["started_ns"]<lock["closed_ns"] or any(
            digest(out/n)!=h for n,h in lock["files"].items()):
        raise ValueError("execution evidence changed")
    model=load_core(study.PARENT/"slow.npz")
    old_catalog=json.loads((study.PARENT/"catalogue.json").read_text())
    catalog=fixed["catalogue"]
    actual=iter(rows(out/"native-actions.jsonl.gz"))
    history=iter(rows(out/"experience.jsonl.gz"))
    stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    counter=Counter()
    io=defaultdict(Counter)
    for w,record in enumerate(rows(study.PARENT/"practice.jsonl.gz")):
        source,initial=inherited(model,record,old_catalog,counter)
        def tests(panel,task,convention,arms,states,controls,step):
            key=panel if panel.startswith("python") else f"{panel}/{task['task']}/{step}"
            for arm in arms:
                row=next(actual)
                if (row["world"],row["panel"],row["checkpoint"],row["arm"])!=(w,panel,step,arm):
                    raise ValueError("missing or out-of-order held-out case")
                outcome=audit_evaluation(cfg,catalog,model,task,convention,states.get(arm),controls,arm,row,counter)
                stats[key][arm][w].append(outcome)
                io[key+"/"+arm]["public_description_bytes"]+=len(canonical(catalog[task["app"]]["options"]))
                io[key+"/"+arm]["goal_bytes"]+=len(task["prompt"].encode())
                for move in row["moves"]:
                    audit_io(io[key+"/"+arm],task,move)

        def acquire(ident,phase,j,convention,state,controls,arm):
            row=next(history)
            if row["world"]!=w:
                raise ValueError("unexpected experience world")
            current=audit_exposure(cfg,catalog,model,w,ident,phase,j,convention,state,controls,arm,row,counter)
            bucket=io[f"experience/{ident}/{phase}/{arm}"]
            bucket["public_description_bytes"]+=len(canonical(catalog[row["item"]["app"]]["options"]))
            bucket["goal_bytes"]+=len(row["item"]["prompt"].encode())
            for move in row["events"]:
                audit_io(bucket,row["item"],move,feedback=True)
            return current

        for panel,idents in cfg["transfer"].items():
            for ident in idents:
                tests(panel,study.item(cfg,w,ident,900,True),0,cfg["transfer_arms"],source,initial,0)

        for t,ident in enumerate(cfg["revision"]):
            before=(w+t)%2
            controls=deepcopy(initial)
            trained=opposite=source["history"]
            for j in range(cfg["training_sweeps"]):
                trained=acquire(ident,"old",j,before,trained,controls,"updated")
                opposite=acquire(ident,"old",j,1-before,opposite,None,"exchange")
            arm_list=("updated","exchange_frozen","linear","literal","recent","lexical")
            tests("preswitch",study.item(cfg,w,ident,700,True),before,arm_list,
                  dict(updated=trained,exchange_frozen=opposite),controls,0)
            current=dict(updated=trained,frozen=trained,zero_updated=source["zero"],
                         exchange_updated=opposite,exchange_frozen=opposite,autonomous=trained)
            for step in range(max(cfg["checkpoints"])+1):
                if step:
                    for arm in ("updated","zero_updated","exchange_updated","autonomous"):
                        current[arm]=acquire(ident,"new",step-1,1-before,current[arm],
                                             controls if arm=="updated" else None,arm)
                if step in cfg["checkpoints"]:
                    tests("revision",study.item(cfg,w,ident,800+step,True),1-before,cfg["revision_arms"],current,controls,step)
    if next(history,None) is not None or next(actual,None) is not None:
        raise ValueError("unscored extra cases")
    ledger=json.loads((out/"closed.json").read_text())
    policy=ledger["policy"]
    if (counter!=ledger["counts"] or ledger["violations"] or policy["policy"]["fds"]!=[0,1,2]
            or policy["policy"]["network_after_seal"] or policy["policy"]["open_files_after_seal"]
            or not policy["policy"]["tsync"] or policy["state_bytes"]!=1024
            or policy["model_sha256"]!=digest(study.PARENT/"slow.npz")
            or any(policy["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
        raise ValueError("all neural calls and native seal did not reconcile")
    report={}
    for key,panel in stats.items():
        values={arm:[np.mean(entities[w],axis=0) for w in range(cfg["worlds"])] for arm,entities in panel.items()}
        report[key]=panel_summary(cfg,values)
    gates={}
    for ident in cfg["revision"]:
        result=report[f"revision/{ident}/{max(cfg['checkpoints'])}"]
        gates[ident]={
            a:("PASS" if m["first"]["contrast"]>=.10 and m["first"]["ci95"][0]>0 else "FAIL")
            for a,m in result.items() if a!="updated"
        }
    save(out/"verified.json",dict(panels=report,revision_gates=gates,worlds=cfg["worlds"],
          native_replayed=sum(x["calls"] for x in io.values()),closed_counts=dict(counter),io=io,
          cross_surface="EXECUTED",changing_native_contract="EXECUTED",production="NOT_RUN",
          real_seven_day="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-clock[0],cpu_s=time.process_time()-clock[1]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    verify(parser.parse_args().out)
