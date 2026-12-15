"""Self-supervised fit over pairs of actual utterances and device outcomes.

Contrasting two passages from the same episode with other passages teaches
co-occurrence, not fact checking. Keep field names only for reporting.
"""
from collections import defaultdict
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

from . import associative as assoc,middle_fit as fit
from .conjecture import digest


def tables(rows,lo,hi):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        key = digest(r["text"])
        if r["seq"]<=lo:
            seen.add(key)
        elif r["seq"]<=hi:
            groups[r["episode"]].append((key,r["kind"]))
    # Unique text on both sides. Don't train a same-string recall shortcut.
    pairs = {}
    for family,items in groups.items():
        for i,(l,k) in enumerate(items):
            if l in seen:
                continue
            for r,t in items[i+1:]:
                if r not in seen and l!=r:
                    pairs.setdefault((l,r,k,t),family)
    return pairs


def load(root):
    root = Path(root)
    meta = fit.read(root/"cache.json")
    budget = fit.read(root/"budget.json")
    if (meta["budget"]!=fit.seal(root/"budget.json") or
            meta["catalog"]!=fit.seal(root/"fragments.json") or
            meta["cache"]!=fit.seal(root/"cache.safetensors") or
            meta["tokens"]>budget["embedding_tokens"] or budget["units"]!=assoc.UNITS or
            budget["active"]!=assoc.ACTIVE):
        raise ValueError("unverified corpus")
    all_rows = fit.read(root/"fragments.json")
    if (max(row["seq"] for row in all_rows)>budget["frontier"] or
            {digest(row["text"]) for row in all_rows}!=set(meta["index"])):
        raise ValueError("changed source boundary")
    x = load_file(root/"cache.safetensors")["embedding"]
    return budget,meta,all_rows,dict(zip(meta["index"],x,strict=True))


def tensors(cache,keys):
    return torch.stack([cache[k] for k in keys])


def network(rows,budget,cache):
    torch.manual_seed(budget["seed"])
    model = assoc.Codebook()
    keys = sorted({digest(row["text"]) for row in rows if row["seq"]<=budget["train_through"]})
    x = tensors(cache,keys)
    model.start(x)
    return model,keys,x


def fit_codes(root,out):
    start = time.monotonic()
    budget,meta,rows,cache = load(root)
    state,keys,x = network(rows,budget,cache)
    ids = {k:i for i,k in enumerate(keys)}
    groups = tables(rows,0,budget["train_through"])
    pairs = sorted({(ids[l],ids[r]) for l,r,k,t in groups})
    train = torch.tensor(pairs)
    opt = torch.optim.AdamW(state.parameters(),lr=budget["lr"])
    # All repeated targets are positives rather than negative distractors.
    related = torch.zeros(len(x),len(x),dtype=torch.bool)
    related[train[:,0],train[:,1]] = True
    stats = []
    updates = budget["steps"]
    consumed = 0
    batch = budget["batch"]
    # Account for each occurrence with the original tokenizer and cap.
    costs = torch.tensor([meta["lengths"][k] for k in keys])
    for step in range(updates):
        i,j = train[torch.randint(len(train),(batch,))].T
        consumed += int(costs[i].sum()+costs[j].sum())
        if consumed>budget["training_token_exposures"] or time.monotonic()-start+meta["seconds"]>budget["wall_s"]:
            raise TimeoutError("association fit allowance")
        direct = torch.cat((x[i],x[j]))
        masked = F.normalize(F.dropout(direct,p=.12))
        recoded = state(masked)
        z,w = recoded.chunk(2)
        left,right = masked.chunk(2)
        similarity = (left @ right.T+state.relate(z,w))/.055
        same = related[i][:,j]
        align = -(F.log_softmax(similarity,-1)*same).sum(-1)/same.sum(-1)
        # Shared sparse atoms reconstruct the uncorrupted original feature.
        target = F.normalize(direct-state.center)
        loss_rec = 1-(state.reconstruct(recoded)*target).sum(-1).mean()
        marginal = recoded.mean(0)
        usage = (marginal*torch.log((marginal*assoc.UNITS).clamp_min(1.e-7))).sum()
        loss = align.mean()+1.5*loss_rec+.18*usage
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(state.parameters(),1.)):
            raise ValueError("nonfinite association gradient")
        stats.append(dict(step=step+1,loss=loss.item(),align=align.mean().item(),
                          reconstruction=loss_rec.item(),atoms=state.atoms.grad.norm().item(),
                          links=state.edges.grad.norm().item(),sample=digest([i.tolist(),j.tolist()]),
                          exposures=consumed))
        opt.step()
    out.mkdir(mode=0o700)
    save_file(state.state_dict(),str(out/"codes.safetensors"))
    # No pickled optimizer or Python imports on restoration.
    save_file({name+"."+k:v for name,p in state.named_parameters()
               for k,v in opt.state[p].items()},str(out/"optimizer.safetensors"))
    fit.emit(out/"steps.json",stats)
    info = dict(training=fit.seal(root/"budget.json"),fit=fit.seal(Path(__file__)),
             keys=digest(keys),pairs=digest(pairs),passages=len(keys),examples=len(pairs),
             turns=len(set(groups.values())),steps=updates,seconds=time.monotonic()-start,
             through=budget["train_through"],exposures=consumed,
             log=fit.seal(out/"steps.json"),state=fit.seal(out/"codes.safetensors"),
             optimizer=fit.seal(out/"optimizer.safetensors"),encoder=meta["revision"],
             signals="unique ordered co-occurrence, denoising; no proposition or goal labels")
    fit.emit(out/"learning.json",info)
    return info


def ranks(scores,truth):
    best = scores.masked_fill(~truth,-torch.inf).amax(1,keepdim=True)
    # Pessimistic ties, independent of chronology of insertion.
    return (scores>=best).sum(1)-((scores==best)&truth).sum(1)+1


def measures(rank):
    return dict(mrr=float(rank.double().reciprocal().mean()),top1=int((rank==1).sum()),
                top5=int((rank<=5).sum()),median=int(rank.median()))


@torch.no_grad()
def evaluate(root,out,split):
    budget,meta,rows,cache = load(root)
    if split not in ("dev","held"):
        raise ValueError("unknown split")
    boundary = budget["dev_through"]
    lo,hi = ((budget["train_through"],boundary) if split=="dev"
             else (boundary,budget["held_through"]))
    pairs = tables(rows,lo,hi)
    initial,keys,_ = network(rows,budget,cache)
    report = fit.read(out/"learning.json")
    if (report["keys"]!=digest(keys) or report["training"]!=fit.seal(root/"budget.json")
            or report["state"]!=fit.seal(out/"codes.safetensors")):
        raise ValueError("wrong checkpoint")
    model = assoc.Codebook()
    model.load_state_dict(load_file(out/"codes.safetensors"))
    prior = {digest(r["text"]) for r in rows if r["seq"]<=lo}
    held = sorted({digest(r["text"]) for r in rows if lo<r["seq"]<=hi}-prior)
    z = model(tensors(cache,held))
    counts = z.argmax(1).bincount(minlength=assoc.UNITS)
    result = dict(state=report["state"],split=split,lower_exclusive=lo,through=hi,items=len(z),
                  occupied=int((counts>0).sum()),recurring=int((counts>1).sum()),largest=int(counts.max()),
                  codes=assoc.UNITS,benchmarks={})
    for target in ("question","idea"):
        eligible = {(l,r):fam for (l,r,k,t),fam in pairs.items() if k=="finding" and t==target}
        if not eligible:
            continue
        left,right = [sorted(set(g)) for g in zip(*eligible)]
        assert set(keys).isdisjoint(left+right)
        a,b = tensors(cache,left),tensors(cache,right)
        truth = torch.tensor([[(l,r) in eligible for r in right] for l in left])
        raw,full = a@b.T,model.score(a,b)
        za,zb = model(a),model(b)
        calibrated = model.background_corrected(a,b)
        no_edges = calibrated+.055*F.normalize(za)@F.normalize(zb).T
        zero = model.relate(za,zb)
        controls = dict(frozen=raw,calibrated=calibrated,initial=initial.score(a,b),shared_only=no_edges,
                    codes_only=zero,learned=full,shuffled=full.roll(1,dims=1))
        n = len(right)
        def chance(k):
            # Minimum rank among k relevant documents under a uniform permutation.
            return sum(math.comb(n-r,k-1)/math.comb(n,k)/r for r in range(1,n-k+2))
        all_ranks = {k:ranks(v,truth) for k,v in controls.items()}
        result["benchmarks"][target] = dict(queries=len(left),candidates=n,turns=len(set(eligible.values())),
                relation_pairs=len(eligible),id=digest([left,right,truth.tolist()]),
                score={k:measures(v) for k,v in all_ranks.items()},
                changed=int((all_ranks["learned"]!=all_ranks["frozen"]).sum()),
                code_changes=int((all_ranks["learned"]!=all_ranks["calibrated"]).sum()),
                edge_changes=int((all_ranks["learned"]!=all_ranks["shared_only"]).sum()),
                directed=float((zero-model.relate(zb,za).T).abs().mean()),
                random_mrr=sum(chance(int(k)) for k in truth.sum(1))/len(left))
    fit.emit(out/("evaluation-"+split+".json"),result)
    return result
