"""P0.1 synthetic public-slot codec and independent world/query evaluator.

No model reads this module's evaluator truth. Neural cores should import only
p01_schema (thin re-export below may be moved to separate module). A world is
sampled with history_seed; query_seed is drawn independently after encoding.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,itertools
import numpy as np
from p01_schema import *
NAMESPACE={"train":101,"dev":202,"regression":303,"confirm":404,"diagnostic":505}
FAMILIES=("F01","F02","F03","F04","F05","F06","F07","D01","D02","D03")
OOD_FAMILIES=("F05_COMB","F05_DEPTH","F04_LENGTH","D02_RULE","D03_COMB","TRANSFER")
@dataclass
class History:
    events:np.ndarray
    world:str
    family:str
    entities:tuple
    nvalues:int
    namespace:str
    source:str
    support_at:int=-1

@dataclass
class Truth:
    values:dict
    links:dict
    rules:dict
    order:tuple
    old_rules:dict
    support_at:int

@dataclass
class Queries:
    features:np.ndarray
    labels:np.ndarray
    strata:list

def _rng(namespace,seed,salt=0):
    if namespace not in NAMESPACE:raise ValueError("namespace")
    return np.random.default_rng(np.random.SeedSequence([NAMESPACE[namespace],int(seed),salt]))

def oracle(events,q,nvalues=4):
    """B2 exact visible-only upper bound. Never imported by formal model."""
    val={};links={};rules={};order=[]
    for row in events: 
        a=decode_event(row); k=a["op"]; e=a["entity"]; b=a["object"]; r=a["relation"]; v=a["value"]; i=a["action"]
        if k in ("SET","REVISE","OBSERVATION"):
            val[e]=v;order.append(e)
        elif k=="MISSING":
            val[e]=None;order.append(e)
        elif k=="LINK":links[e,r]=b
        elif k=="UNLINK":links.pop((e,r),None)
        elif k=="RULE_OBS":rules[i]=v
        elif k=="TRANSITION":
            u=val.get(e);d=rules.get(i)
            val[e]=(u+d)%nvalues if u is not None and d is not None else None;order.append(e)
    b=decode_query(q);k=b["op"];e=b["entity"];r=b["relation"]; hops=b["hops"]; actions=b["actions"]
    if k=="RULE":
        z=rules.get(actions[0]) if len(actions)==1 else None
        return UNKNOWN if z is None else z
    if k=="FOLLOW":
        for _ in range(hops):
            e=links.get((e,r))
            if e is None:return UNKNOWN
    z=val.get(e)
    if k in ("PREDICT","FOLLOW"):
        for a in actions:
            if z is None or a not in rules:return UNKNOWN
            z=(z+rules[a])%nvalues
    return UNKNOWN if z is None else z

# Rule OOD is permutation tuple parity split, disjoint from train.
RULES=tuple(itertools.permutations(range(4)))
RULE_TRAIN=tuple(r for r in RULES if sum(r[i]>r[j] for i in range(4) for j in range(i+1,4))%2==0)
RULE_TEST=tuple(r for r in RULES if r not in RULE_TRAIN)
# Hold out ordered adjacent action pairs with modular difference 2.
ACTION_TRAIN=tuple((a,b) for a in range(4) for b in range(4) if (a-b)%4!=2)
ACTION_TEST=tuple((a,b) for a in range(4) for b in range(4) if (a-b)%4==2)
def sample_history(namespace,seed,family,entities=4,length=None,distractors=0,nvalues=4):
    if family not in FAMILIES+OOD_FAMILIES:raise ValueError(family)
    if namespace=="train" and family in OOD_FAMILIES:raise ValueError("holdout family unavailable to training")
    if not 1<=entities<=8 or not 0<=distractors<=64 or nvalues not in (4,8):raise ValueError("world size")
    rng=_rng(namespace,seed,0)
    n=1 if family=="F01" else max(2,entities)
    if family in ("F05","F05_COMB","F05_DEPTH","F06","TRANSFER"): n=max(4,n)
    ids=tuple(int(x) for x in rng.choice(16,size=n,replace=False))
    spare=tuple(i for i in range(16) if i not in ids)
    es=[]; vals={};links={};rules={};old={}; order=[]
    def emit(op,e=None,b=None,r=None,v=None,a=None):
        es.append(event(op,e,b,r,v,a,int(rng.integers(1,6))))
        if op in ("SET","REVISE","OBSERVATION"):vals[e]=v;order.append(e)
        elif op=="MISSING":vals[e]=None;order.append(e)
        elif op=="LINK":links[e,r]=b
        elif op=="UNLINK":links.pop((e,r),None)
        elif op=="RULE_OBS":rules[a]=v
        elif op=="TRANSITION":vals[e]=(vals[e]+rules[a])%nvalues;order.append(e)
    # No shortcut through entity ordering: random ids and values independent of order.
    for e in rng.permutation(ids):
        emit("SET",int(e),v=int(rng.integers(nvalues)))
    if family in ("F03","F04","F04_LENGTH"):
        for e in rng.choice(ids,size=max(1,n//2),replace=False):
            e=int(e);emit("REVISE",e,v=(vals[e]+int(rng.integers(1,nvalues)))%nvalues)
        if family=="F03" and rng.random()<.18:emit("MISSING",int(rng.choice(ids)))
    if family in ("F05","F05_COMB","F05_DEPTH","F06","TRANSFER"):
        # Train relation graphs are directed cycles, composition OOD uses arbitrary
        # target maps with tails and loops. Every relation label train-covered.
        for r in range(3):
            perm=list(map(int,rng.permutation(ids)))
            if family in ("F05_COMB","TRANSFER"):
                # Force a loop/tail or multiple components: mutually exclusive
                # topology vs trained single n-cycle. A self-loop suffices.
                mapping=dict(zip(ids,map(int,rng.choice(ids,size=n,replace=True))))
                loop=int(rng.choice(ids));mapping[loop]=loop
            else:mapping={a:perm[(i+1)%n] for i,a in enumerate(perm)}
            for e in rng.permutation(ids):
                e=int(e);emit("LINK",e,b=mapping[e],r=r)
            # Train UNLINK as a legitimate visible state revision. Occasionally
            # remove an edge (unknown reachable relation), otherwise re-link.
            if rng.random()<.3:
                e=int(rng.choice(ids));emit("UNLINK",e,r=r)
                if rng.random()<.65:emit("LINK",e,b=mapping[e],r=r)
    if family in ("D01","D02","D03","F06","F07","D02_RULE","D03_COMB","TRANSFER"):
        opts=RULE_TEST if family=="D02_RULE" else RULE_TRAIN
        rr=opts[int(rng.integers(len(opts)))]
        if nvalues==8:rr=tuple((v+int(rng.integers(2))*4)%8 for v in rr)
        for a in rng.permutation(4):
            a=int(a);emit("RULE_OBS",v=rr[a],a=a)
        if family in ("D01","D02","D03","F06","D02_RULE","D03_COMB","TRANSFER"):
            for _ in range(n):
                emit("TRANSITION",int(rng.choice(ids)),a=int(rng.integers(4)))
    support_at=-1
    if family=="F07":
        old=rules.copy();support_at=len(es)
        a=int(rng.integers(4));emit("RULE_OBS",v=(rules[a]+int(rng.integers(1,nvalues)))%nvalues,a=a)
    if family=="F04_LENGTH":distractors=max(40,distractors)
    if length is not None:
        if length<len(es):raise ValueError("requested length truncates necessary evidence")
        distractors=max(distractors,length-len(es))
    # Fixed visible irrelevant content; never writes to queried IDs. Use GAP and
    # true irrelevant SET/OBS to avoid relying on bespoke DISTRACTOR marker.
    extra=[]
    for j in range(distractors):
        op=("SET","OBSERVATION","DISTRACTOR","GAP")[int(rng.integers(4))]
        if op=="GAP":extra.append(event(op,elapsed=int(rng.integers(1,6))))
        else:extra.append(event(op,int(rng.choice(spare)),value=int(rng.integers(nvalues)),elapsed=int(rng.integers(1,6))))
    # Suffix distractions serve strongest delayed retention control: base history
    # is identical for each difficulty given same seed; no truth altered.
    es.extend(extra)
    wid=f"{namespace}:{family}:{seed}"
    h=History(np.stack(es),wid,family,ids,nvalues,namespace,wid,support_at)
    return h,Truth(vals,links,rules,tuple(order),old,support_at)

def truth_gold(t,q,nvalues=4):
    """Independent simulator target; separate from B2 replay implementation."""
    b=decode_query(q); k=b["op"];e=b["entity"];r=b["relation"];aa=b["actions"]
    if k=="RULE":
        value=t.rules.get(aa[0])
        return UNKNOWN if value is None else value
    if k=="FOLLOW":
        for _ in range(b["hops"]):
            if (e,r) not in t.links:return UNKNOWN
            e=t.links[e,r]
    y=t.values.get(e)
    if y is None:return UNKNOWN
    for a in aa:
        if a not in t.rules:return UNKNOWN
        y=(y+t.rules[a])%nvalues
    return y

def sample_queries(h,truth,query_seed,n=4):
    rng=_rng(h.namespace,query_seed,0x5155)
    if not 1<=n<=64:raise ValueError("n")
    fs=[];labels=[];ss=[]
    targets=list(map(int,rng.permutation(h.entities)))
    # Interleave every entity before repeating. Query values derive only from
    # visible histories in evaluator, not from generator-private latent rules.
    for j in range(n):
        e=targets[j%len(targets)]
        f=h.family;op="VALUE";r=None;hop=None; aa=()
        if f in ("F05","F05_COMB","F05_DEPTH","F06","TRANSFER"):
            op="FOLLOW";r=int(rng.integers(3));hop=int(rng.integers(4,7)) if f=="F05_DEPTH" else 1+j%3
            if f=="TRANSFER":aa=tuple(ACTION_TRAIN[int(rng.integers(len(ACTION_TRAIN)))])
            if f=="F06" and j%2==1:
                op="PREDICT";r=None;hop=None;aa=tuple(ACTION_TRAIN[int(rng.integers(len(ACTION_TRAIN)))])
        elif f in ("D02","D02_RULE"):
            op="PREDICT";aa=(j%4,)
        elif f in ("D03","D03_COMB"):
            op="PREDICT";opts=ACTION_TEST if f=="D03_COMB" else ACTION_TRAIN
            aa=tuple(opts[int(rng.integers(len(opts)))])
            if j%2==1 and f=="D03":aa=aa+(int(rng.choice([b for a,b in ACTION_TRAIN if a==aa[-1]])),)
        elif f=="F07":
            op="RULE";aa=(j%4,);e=None
        q=query(op,e,r,hop,aa)
        gold=truth_gold(truth,q,h.nvalues)
        d={"world":h.world,"family":f,"query_op":op,"entity":e,"nonlast":e is not None and e!=truth.order[-1],"unknown":gold==UNKNOWN,"distinguishing":False,"new_rule":None}
        if op=="FOLLOW" and hop>1:
            one=query("FOLLOW",e,r,1,aa);d["distinguishing"]=oracle(h.events,one,h.nvalues)!=gold
        if f=="F07":d["new_rule"]=truth.old_rules.get(aa[0])!=truth.rules.get(aa[0])
        fs.append(q);labels.append(gold);ss.append(d)
    return Queries(np.stack(fs),np.asarray(labels,dtype=np.int64),ss)

def batch_worlds(namespace,seeds,family,entities=4,n=4,distractors=0,nvalues=4):
    """History and separately allocated truth returned; caller must encode first."""
    return [sample_history(namespace,int(s),family,entities,distractors=distractors,nvalues=nvalues) for s in seeds]

def B0(q,nvalues=4):
    """Known-label chance classifier. Deterministic uniform, not fitted on test truth."""
    p=np.zeros(NCLASS,np.float64);p[:nvalues]=1/nvalues;return p

def B1(events,q,nvalues=4,mode="last"):
    """Cheap evaluator-only nonsemantic recency heuristic."""
    vals=[a["value"] for a in map(decode_event,events) if a["op"] in ("SET","REVISE","OBSERVATION") and a["value"] is not None]
    if not vals:return 0
    if mode=="last":return vals[-1]
    if mode=="first":return vals[0]
    if mode=="majority":return int(np.bincount(vals,minlength=nvalues).argmax())
    raise ValueError(mode)

def paired_history(h,q):
    """Evaluator-only same query, rotate all legal SET/REVISE/OBS values by 1.
    For value/follow/predict (not RULE), all true reachable known labels rotate;
    unknown stays unknown; distractors don't matter.
    """
    z=h.events.copy()
    for a in z:
        d=decode_event(a)
        if d["op"] in ("SET","REVISE","OBSERVATION") and d["value"] is not None:
            v=(d["value"]+1)%h.nvalues;a[VALUE]=0;a[VALUE.start+v]=1
    return z,oracle(z,q,h.nvalues)

def dataset_hash(worlds):
    d=hashlib.sha256()
    for h,qs in worlds:
        d.update(h.world.encode());d.update(h.events.astype("<f4").tobytes());d.update(qs.features.astype("<f4").tobytes());d.update(qs.labels.astype("<i8").tobytes())
    return d.hexdigest()
