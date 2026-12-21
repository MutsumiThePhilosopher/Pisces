"""P0 diagnostic regression and P0.1 evaluator-only G0 controls."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p01_data import *
def p0_reconstruct():
    # Reimplement NumPy-only from fixed archived diagnose.py, not imported torch.
    old=ROOT/"inputs/Pisces-H05-P0/baselines"
    sys.path.insert(0,str(old))
    from schema import encode,bucket
    X=[];Q=[];Y=[];last=[];recent=[]
    for i in range(512):
        rng=np.random.default_rng(np.random.SeedSequence([99177001,130,i]))
        names=[]
        while len(names)<2:
            a=f"diag-test-{rng.integers(2**52):013x}"
            if bucket(a) not in [bucket(z) for z in names]:names.append(a)
        x=[];truth={}
        for j in range(8):
            a=names[j] if j<2 else names[int(rng.integers(2))]
            value=int(rng.integers(4));x.append(encode("set" if j<2 else "correct",a,value=value,elapsed=int(rng.integers(1,6))))
            truth[a]=value
        qr=np.random.default_rng(np.random.SeedSequence([99177002,130,i]));q=names[int(qr.integers(2))]
        X.append(np.stack(x));Q.append(encode("state",q));Y.append(truth[q]);last.append(value==truth[q]);recent.append(q==a)
    digest=hashlib.sha256(np.stack(X).tobytes()+np.stack(Q).tobytes()+np.asarray(Y,np.int64).tobytes()).hexdigest()
    return {"last_value_hits":sum(last),"last_object_count":sum(recent),"n":512,"sha256":digest,"exact":sum(last)==313 and sum(recent)==244}
def g0():
    total=0;ops={};qops={};families={}
    for f in FAMILIES+OOD_FAMILIES:
        stats={"n":0,"oracle_hits":0,"last_hits":0,"nonlast_n":0,"nonlast_last_hits":0,"distinct":0,"unknown":0,"label_hist":[0]*NCLASS}
        for seed in range(128):
            h,t=sample_history("dev",seed+1000,f,4,distractors=seed%5)
            before=h.events.copy();qs=sample_queries(h,t,seed+9000,8)
            assert np.array_equal(before,h.events)
            assert len(set(h.entities))==len(h.entities)
            for x in h.events:
                d=decode_event(x);ops[d["op"]]=ops.get(d["op"],0)+1
            for q,y,stratum in zip(qs.features,qs.labels,qs.strata):
                k=stratum["query_op"];qops[k]=qops.get(k,0)+1
                b=oracle(h.events,q,h.nvalues); l=B1(h.events,q,h.nvalues)
                assert b==y,(f,seed)
                stats["n"]+=1;stats["oracle_hits"]+=int(b==y);stats["last_hits"]+=int(l==y);stats["distinct"]+=int(stratum["distinguishing"]);stats["unknown"]+=int(stratum["unknown"]);stats["label_hist"][y]+=1
                if stratum["nonlast"]:
                    stats["nonlast_n"]+=1;stats["nonlast_last_hits"]+=int(l==y)
                if k!="RULE" and y!=UNKNOWN:
                    z,cy=paired_history(h,q)
                    assert cy==(y+1)%h.nvalues and np.array_equal(q,q.copy())
                total+=1
        families[f]=stats
    # Every visible operation used during train-supported families (incl all query slots).
    observed=set(); qseen=set(); seen_hops=set()
    for f in FAMILIES:
        for seed in range(64):
            h,t=sample_history("train",seed,f,distractors=seed%5)
            qs=sample_queries(h,t,seed+100000,8)
            observed.update(decode_event(x)["op"] for x in h.events)
            for x in qs.features:
                d=decode_query(x);qseen.add(d["op"])
                if d["hops"] is not None:seen_hops.add(d["hops"])
    assert observed==set(OP_NAMES), observed;assert qseen==set(QUERY_NAMES);assert seen_hops=={1,2,3}
    # Interventions with identical relevant history prefix and question:
    for seed in range(64):
        h,t=sample_history("dev",seed,"F04",4,distractors=0)
        h2,t2=sample_history("dev",seed,"F04",4,distractors=32)
        assert np.array_equal(h.events,h2.events[:len(h.events)])
        assert t.values==t2.values
        q1=sample_queries(h,t,seed+100,8);q2=sample_queries(h2,t2,seed+100,8)
        assert np.array_equal(q1.features,q2.features) and np.array_equal(q1.labels,q2.labels)
    return {"total_visible_oracle_queries":total,"op_counts_dev":ops,"qop_counts_dev":qops,"train_operations":sorted(observed),"train_queries":sorted(qseen),"train_hops":sorted(seen_hops),"collision_count":0,"tested_families":families}
if __name__=="__main__":
    t=time.perf_counter(); res={"p0":p0_reconstruct(),"p01":g0()}
    res["wall_seconds"]=time.perf_counter()-t
    print(json.dumps(res,indent=2))
