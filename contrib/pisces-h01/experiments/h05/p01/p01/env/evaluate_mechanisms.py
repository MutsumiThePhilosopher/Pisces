"""Evaluator-only G6/G7 protocol and trainable helpers, no automatic runs.

Requires a local CPU torch and actual candidate core. No dependency/model fetch.
These numerical evaluation functions are NOT a strict sealed worker. The caller
must use the reviewed P0/P0.1 sealed boundary for strict N-closed claims.
"""
from __future__ import annotations
from dataclasses import asdict
import numpy as np
from p01_schema import (
    decode_event,decode_query,VALUE,UNKNOWN,
)
from .plastic_support import sample_queries_after_encoding as f07_sample_queries
from p01.models.upstream_interventions import (
    clone_state,model_digest,cmm_query,cmm_history,plastic_query,plastic_history,
)

def tensor(x):
    import torch
    return torch.from_numpy(np.ascontiguousarray(x)).float()

def basic_encode(core, visible, initial=None):
    s=core.initialize(batch=1) if initial is None else initial
    for x in visible:s=core.observe(s,tensor(x).unsqueeze(0))
    return s

def clone_any(s):
    if isinstance(s,tuple):return clone_state(s)
    if hasattr(s,"clone"):return s.clone()
    if isinstance(s,dict):return {k:clone_any(v) for k,v in s.items()}
    raise TypeError("unknown state declaration; do not infer arbitrary snapshot structure")

def basic_read(core,state,q,ticks):
    q=tensor(q).unsqueeze(0);s=core.begin_query(clone_any(state),q)
    s=core.think(s,ticks)
    return core.readout_tensor(s)

def _row(logits,gold,stratum,condition,ticks,query,donor_gold=None):
    import torch
    probs=torch.softmax(logits.detach().cpu(),dim=-1).reshape(-1)
    p=int(probs.argmax())
    return {"condition":condition,"stratum":stratum,"gold":int(gold),"prediction":p,"correct":p==int(gold),
            "query":decode_query(query),"donor_gold":None if donor_gold is None else int(donor_gold),
            "donor_correct":None if donor_gold is None else p==int(donor_gold),"ticks":ticks,
            "probabilities":probs.tolist()}

def support_loss(core,world,query_seed,ticks):
    """Teacher-free differentiable OLD then SUPPORT episode.
    The same history is encoded once, then independent q/state copies. Both
    old- and new-context query labels reach encoder/fast state by CE. Slow
    weight optimizer belongs to the outer trainer, never to evaluation.
    """
    import torch
    from torch.nn.functional import cross_entropy
    old=basic_encode(core,world.old)
    after=basic_encode(core,world.support,clone_any(old))
    qs=f07_sample_queries(world,query_seed)  # only after both history snapshots
    losses=[]
    for q,label in zip(qs.features,qs.truth_after):
        out=basic_read(core,after,q,ticks)
        losses.append(cross_entropy(out,torch.tensor([int(label)])))
    return torch.stack(losses).mean()  # one world is one independent unit

def evaluate_support_world(core,world,query_seed,ticks=0,family="baseline"):
    """
    Build native old/support, donor-support and plastic pathway variants before
    drawing q. Then evaluate independent readout conditions; no slow updates.
    Return separate OLD-before, OLD-after, NEW seen/unseen measures.
    """
    import torch
    core.eval()
    weights=model_digest(core)
    rows=[]; audits=[]
    with torch.inference_mode():
        old=basic_encode(core,world.old)
        after=basic_encode(core,world.support,clone_any(old))
        donor=basic_encode(core,world.donor_support,clone_any(old))
        # Stage-specific interventions: preserve other paths and data.
        if family=="plastic":
            support_t=tensor(world.support).unsqueeze(1)
            old_t=tensor(world.old).unsqueeze(1)
            s0=core.initialize(batch=1)
            sup_off,a=plastic_history(core,old,support_t,"off","support");audits.append(asdict(a))
            sup_frozen,a=plastic_history(core,old,support_t,"fixed","support");audits.append(asdict(a))
            old_off,a=plastic_history(core,s0,old_t,"off","old");audits.append(asdict(a))
            all_off,a=plastic_history(core,old_off,support_t,"off","support");audits.append(asdict(a))
        qs=f07_sample_queries(world,query_seed)
        for q,b,a,d,stratum in zip(qs.features,qs.truth_before,qs.truth_after,qs.truth_donor,qs.strata):
            for label,state,gold in (("before_support",old,b),("after_support_native",after,a),("donor_native",donor,d)):
                result=basic_read(core,state,q,ticks)
                rows.append(_row(result,gold,stratum,label,ticks,q,d))
            if family=="plastic":
                for condition,s,specific in (
                    ("history_support_off",sup_off,"native"),("history_support_frozen",sup_frozen,"native"),
                    ("history_old_support_query_off",all_off,"off_query_P"),
                    ("query_native_audit",after,"native"),("query_freeze_P",after,"freeze_P"),
                    ("query_clear_P",after,"clear_P"),("query_off_P",after,"off_query_P"),
                    ("query_swap_P",after,"swap_P"),("query_clear_raw_sync",after,"clear_raw_sync"),
                    ("query_swap_raw_sync",after,"swap_raw_sync"),
                ):
                    outputs,_,audit=plastic_query(core,s,tensor(q).unsqueeze(0),ticks,specific,donor)
                    rows.append(_row(outputs[-1],a,stratum,condition,ticks,q,d))
                    audits.append({"condition":condition,"query":decode_query(q),"audit":asdict(audit)})
        if model_digest(core)!=weights:raise RuntimeError("slow parameters changed across support/query")
    return {"source_group":world.source_group,"mode":world.mode,"split":world.split,
            "weights_hash_before_after":weights,"rows":rows,"audits":audits,
            "boundaries":"trusted numerical evaluator; not strict N-closed; query drawn after encoding all snapshots"}

def _rotate_history_values(visible,nvalues):
    """Paired donor built before question; edit all *visible* effective writes."""
    z=visible.copy()
    for x in z:
        f=decode_event(x)
        if f["op"] in ("SET","REVISE","OBSERVATION") and f["value"] is not None:
            old=int(f["value"]);x[VALUE]=0;x[VALUE.start+(old+1)%nvalues]=1
    return z

def cmm_loss(core,h,truth,query_seed,n=4,ticks=0):
    """G6 multi-query objective for shared F02/F03/F04; no future q at encoding."""
    import torch
    from torch.nn.functional import cross_entropy
    from p01_data import sample_queries
    history=basic_encode(core,h.events)
    qs=sample_queries(h,truth,query_seed,n)
    return torch.stack([cross_entropy(basic_read(core,history,q,ticks),torch.tensor([int(y)]))
                        for q,y in zip(qs.features,qs.labels)]).mean()

def evaluate_cmm_world(core,h,truth,query_seed,n=4,ticks=0,family="cmm"):
    """G6 shared data protocol; all paired/ablation histories encoded before q."""
    import torch
    from p01_data import sample_queries,oracle
    if h.family not in ("F02","F03","F04","F04_LENGTH"):
        raise ValueError("use established binding/revision/interference protocol")
    core.eval();weights=model_digest(core)
    rows=[];audits=[]
    with torch.inference_mode():
        original=basic_encode(core,h.events)
        donor_h=_rotate_history_values(h.events,h.nvalues)
        donor=basic_encode(core,donor_h)
        if family=="cmm":
            ev=tensor(h.events).unsqueeze(1)
            persist_off,au=cmm_history(core,core.initialize(batch=1),ev,"no_persistent_write")
            audits.append(asdict(au))
            strict_off,au=cmm_history(core,core.initialize(batch=1),ev,"strict_readonly")
            audits.append(asdict(au))
        qs=sample_queries(h,truth,query_seed,n)
        for q,y,stratum in zip(qs.features,qs.labels,qs.strata):
            d=oracle(donor_h,q,h.nvalues)
            st="nonlast" if stratum["nonlast"] else "last"
            if family=="baseline":
                logits=basic_read(core,original,q,ticks)
                rows.append(_row(logits,y,st,"native",ticks,q,d))
            else:
                for condition,source,readmode in (
                    ("native_readwrite",original,"native"),("readonly_B_baseline",original,"readonly"),
                    ("clear_B_all_ticks",original,"clear_B"),("swap_B_all_ticks",original,"swap_B"),
                    ("no_read_B_all_ticks",original,"no_read"),("history_discard_persistent_write",persist_off,"readonly"),
                    ("history_strict_no_write",strict_off,"readonly"),("donor_readonly_B",donor,"readonly"),
                ):
                    outputs,_,audit=cmm_query(core,source,tensor(q).unsqueeze(0),ticks,readmode,donor)
                    rows.append(_row(outputs[-1],d if condition=="donor_readonly_B" else y,st,condition,ticks,q,d))
                    audits.append({"condition":condition,"query":decode_query(q),"audit":asdict(audit)})
        if model_digest(core)!=weights:raise RuntimeError("slow weights changed in evaluation")
    return {"world":h.world,"rows":rows,"audits":audits,"ticks":ticks,
            "weights_hash_before_after":weights,"boundary":"trusted numerical evaluation; not strict N-closed"}
