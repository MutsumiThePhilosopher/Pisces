#!/usr/bin/env python3
"""CPU reduced-budget upstream Sakana CTM parity reproduction, not Pisces integration.

Labels are generated only by the data/scorer. Models receive the entire static input
(as in paper section 8), not a historical stream; therefore this is not N-closed
or a PS-08 success. Import/execute original CTM, LSTM and parity_loss unmodified.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

# Set before importing BLAS/deep learning.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
PIN = "4a6c9c3a7fb5dc4bca6381cc7883a3b9252c6466"
sys.path.insert(0, str(UPSTREAM))
from models.ctm import ContinuousThoughtMachine
from models.lstm import LSTMBaseline
from utils.losses import parity_loss


def bits(ids, length):
    raw = ((ids[:, None] >> torch.arange(length)) & 1).to(torch.float32)
    x = raw * 2 - 1
    # Identical target definition to upstream ParityDataset, but a fixed
    # disjoint ID universe for unseen test sequences. IDs never enter model.
    y = ((x == -1).long().cumsum(1) % 2).long()
    return x, y


def datasets(length):
    if length != 16:
        raise ValueError("this preregistered split uses 16 bits")
    full = torch.arange(2**length, dtype=torch.int64)
    x, _ = bits(full, length)
    negatives = (x == -1).sum(1)
    # Out-of-distribution extreme class, held out from both train and IID.
    extreme = (negatives <= 2) | (negatives >= length - 2)
    iid = full[~extreme]
    rng = torch.Generator().manual_seed(20261221)
    iid = iid[torch.randperm(len(iid), generator=rng)]
    test, val, train = iid[:512], iid[512:1024], iid[1024:]
    assert not (set(train.tolist()) & set(test.tolist()))
    assert len(train) + len(test) + len(val) + int(extreme.sum()) == len(full)
    return train, val, test, full[extreme]


def sha_ids(ids):
    return hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest()


class FeedForward(nn.Module):
    """Untied residual stack, no recurrence, sees exact same static input."""
    def __init__(self, length, width, depth):
        super().__init__()
        self.input = nn.Linear(length, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.out = nn.Linear(width, 2 * length)
        self.length = length

    def forward(self, x):
        z = F.gelu(self.input(x))
        for layer in self.layers:
            z = z + F.gelu(layer(z))
        logits = self.out(z)
        return logits[:, :, None], None, None


def make_model(name, length, iterations, width):
    common = dict(iterations=iterations, d_input=16, heads=2,
                  backbone_type="parity_backbone",
                  positional_embedding_type="custom-rotational-1d",
                  out_dims=length*2, prediction_reshaper=[length, 2], dropout=0.)
    if name == "ctm":
        return ContinuousThoughtMachine(d_model=32, n_synch_out=12,
                  n_synch_action=12, synapse_depth=1, memory_length=4,
                  deep_nlms=True, memory_hidden_dims=4, do_layernorm_nlm=False,
                  neuron_select_type="random", n_random_pairing_self=0, **common)
    if name == "lstm":
        return LSTMBaseline(d_model=width, num_layers=1, **common)
    if name == "ff":
        return FeedForward(length, width, iterations)
    raise KeyError(name)


def altered_ctm(model, x, intervention):
    """Reference order from upstream models/ctm.py with evaluation-only interventions.
    No training depends on this path. Identity-mode logits must exactly agree
    with normal upstream forward before any ablation is accepted.
    """
    B = x.shape[0]
    kv = model.compute_features(x)
    trace = model.start_trace.unsqueeze(0).expand(B, -1, -1)
    z = model.start_activated_state.unsqueeze(0).expand(B, -1)
    aA = bA = None
    rA = torch.exp(-model.decay_params_action.clamp(0, 15)).unsqueeze(0).expand(B, -1)
    rO = torch.exp(-model.decay_params_out.clamp(0, 15)).unsqueeze(0).expand(B, -1)
    _, aO, bO = model.compute_synchronisation(z, None, None, rO, "out")
    seq, cert = [], []
    frozen = None
    for t in range(model.iterations):
        if t == 2 and intervention == "swap":
            # Fixed deterministic cross-example state permutation; current input
            # remains unchanged, including its own projected KV. Swap all
            # recurrent state components as one unit.
            trace, z, aA, bA, aO, bO = [v.roll(1, 0) for v in (trace, z, aA, bA, aO, bO)]
        syncA, aA, bA = model.compute_synchronisation(z, aA, bA, rA, "action")
        q = model.q_proj(syncA).unsqueeze(1)
        attn, _ = model.attention(q, kv, kv, average_attn_weights=False, need_weights=True)
        state = model.synapses(torch.cat((attn.squeeze(1), z), dim=-1))
        trace = torch.cat((trace[:, :, 1:], state.unsqueeze(-1)), dim=-1)
        z = model.trace_processor(trace)
        syncO, aO, bO = model.compute_synchronisation(z, aO, bO, rO, "out")
        pred = model.output_projector(syncO)
        # Freeze complete state and its actual readout after one tick, while
        # executing all subsequent computations and discarding their result.
        if t == 0:
            frozen = (trace, z, aA, bA, aO, bO, pred)
        elif intervention == "freeze":
            trace, z, aA, bA, aO, bO, pred = frozen
        seq.append(pred)
        cert.append(model.compute_certainty(pred))
    return torch.stack(seq, -1), torch.stack(cert, -1)


def scores(logits, targets, length):
    pred = logits.reshape(-1, length, 2, logits.shape[-1]).argmax(2)
    good = pred.eq(targets[:, :, None])
    return {
        "accuracy_per_tick": good.float().mean((0, 1)).tolist(),
        "exact_sequence_per_tick": good.all(1).float().mean(0).tolist(),
        "tail_half_per_tick": good[:, length//2:].float().mean((0, 1)).tolist(),
        "final_position_accuracy": good[:, :, -1].float().mean(0).tolist(),
    }, pred


def evaluate(model, ids, length, name, batch_size):
    ts = time.perf_counter()
    model.eval()
    preds, cs, ys = [], [], []
    controls = {"freeze": [], "swap": []}
    max_identity_error = 0.
    with torch.no_grad():
        for batch in ids.split(batch_size):
            x, y = bits(batch, length)
            logits, certainty, _ = model(x)
            preds.append(logits)
            ys.append(y)
            if certainty is not None:
                cs.append(certainty)
            if name == "ctm":
                pcheck, _ = altered_ctm(model, x, "identity")
                delta = (logits - pcheck).abs().max().item()
                max_identity_error = max(max_identity_error, delta)
                if not torch.allclose(logits, pcheck, rtol=1e-5, atol=1e-6):
                    raise RuntimeError(f"invalid ablation runner: {delta}")
                for mode in controls:
                    p, _ = altered_ctm(model, x, mode)
                    controls[mode].append(p)
    y, logits = torch.cat(ys), torch.cat(preds)
    stats, pred = scores(logits, y, length)
    if cs:
        cert = torch.cat(cs)
        idx = cert[:, 1].argmax(1)
        chosen = pred[torch.arange(len(pred)), :, idx]
        stats["causal_certainty_choice_accuracy_full_budget"] = chosen.eq(y).float().mean().item()
        stats["certainty_choice_tick_mean_1indexed"] = 1 + idx.float().mean().item()
    if name == "ctm":
        stats["intervention_identity_max_error"] = max_identity_error
        for mode, vals in controls.items():
            stats["intervention_" + mode] = scores(torch.cat(vals), y, length)[0]
    bad = (~pred[:, :, -1].eq(y).all(1)).nonzero().flatten()[:5]
    if len(bad):
        xx, yy = bits(ids[bad], length)
        stats["failure_examples_final_tick"] = [
            {"x": x.tolist(), "truth": target.tolist(), "pred": got.tolist()}
            for x, target, got in zip(xx, yy, pred[bad, :, -1])]
    stats["n"] = len(y)
    stats["wall_sec_including_diagnostics"] = time.perf_counter() - ts
    return stats


def inference_cost(model, x, n=10):
    model.eval()
    with torch.no_grad():
        model(x)
        t = time.perf_counter()
        for _ in range(n):
            model(x)
        wall = (time.perf_counter() - t) / n
        # Counts only profiler supported operations; not full FLOP accounting.
        # Profile once, outside measured timing. Actual wall time also reported.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    with_flops=True) as p:
            model(x)
        flops = sum(e.flops or 0 for e in p.key_averages())
    return {"wall_sec_per_batch":wall, "profile_counted_flops_per_batch":flops,
            "profile_batch":len(x)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", choices=("ctm","lstm","ff"), required=True)
    ap.add_argument("--seed",type=int, required=True)
    ap.add_argument("--steps",type=int,default=350)
    ap.add_argument("--ticks",type=int,default=8)
    ap.add_argument("--length",type=int,default=16)
    ap.add_argument("--width",type=int,default=32)
    ap.add_argument("--batch",type=int,default=32)
    ap.add_argument("--lr",type=float,default=0.002)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    # Full checkout is used in original runs. The packaged minimal source archive
    # can be independently verified by its file SHA256 list without a .git.
    if (UPSTREAM/".git").exists():
        sha=subprocess.check_output(["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip()
        if sha!=PIN or subprocess.check_output(["git","-C",str(UPSTREAM),"status","--porcelain"],text=True).strip():
            raise RuntimeError("upstream pin mismatch or dirty tree")
    for line in (HERE/"upstream_source_sha256.txt").read_text().splitlines():
        expected, rel=line.split(None,1)
        if hashlib.sha256((UPSTREAM/rel).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f"upstream source digest mismatch: {rel}")
    sha=PIN
    train,val,test,ood=datasets(a.length)
    model=make_model(a.model,a.length,a.ticks,a.width)
    dummy,_=bits(train[:a.batch],a.length)
    model(dummy) # lazy param initialization
    count=sum(p.numel() for p in model.parameters())
    cost=inference_cost(model,dummy)
    print(f"model={a.model}, seed={a.seed}, parameters={count}, cost={cost}",flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.)
    # RNG for training samples separate from model initialization.
    rng=torch.Generator().manual_seed(a.seed+90210)
    progress=[]
    train_start=time.perf_counter()
    grad0={}
    model.train()
    for step in range(a.steps):
        ids=train[torch.randint(len(train),(a.batch,),generator=rng)]
        x,y=bits(ids,a.length)
        pred,certainty,_=model(x)
        pred=pred.reshape(-1,a.length,2,pred.shape[-1])
        if a.model=="ctm":
            loss,_=parity_loss(pred,certainty,y,True)
        elif a.model=="lstm":
            # Paper uses final CE for baseline; repository's parity_loss also
            # averages min-ce and final (despite prose). Prefer paper's stated CE.
            loss=F.cross_entropy(pred[:,:,:,-1].flatten(0,1),y.flatten())
        else:
            loss=F.cross_entropy(pred[:,:,:,-1].flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step==0:
            grad0={k:float(p.grad.norm()) if p.grad is not None else None
                   for k,p in model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        opt.step()
        if step==0 or (step+1)%100==0 or step+1==a.steps:
            predy=pred[:,:,:,-1].argmax(2)
            progress.append({"step":step+1,"loss":float(loss.detach()),
                             "batch_final_acc":predy.eq(y).float().mean().item()})
            print(json.dumps(progress[-1]),flush=True)
    train_sec=time.perf_counter()-train_start
    results={"upstream_commit":sha,"model":a.model,"seed":a.seed,"steps":a.steps,
             "ticks":a.ticks,"length":a.length,"width":a.width,"batch":a.batch,
             "lr":a.lr,"parameters":count,"config_ctm":{"d_model":32,"d_input":16,"sync_out":12,"sync_action":12,"M":4,"heads":2,"nlm_hidden":4,"selection":"random"},
             "dependency_versions":{"torch":torch.__version__,"numpy":np.__version__,"python":sys.version},
             "data":{"split_seed":20261221,"train_n":len(train),"val_n":len(val),"test_n":len(test),"ood_n":len(ood),
                     "sha_ids":{k:sha_ids(v) for k,v in [("train",train),("val",val),("test",test),("ood",ood)]}},
             "compute":cost,"training_sec":train_sec,"samples_seen":a.steps*a.batch,
             "seed0_first_step_gradient_norm":grad0,"training_curve":progress}
    # Save model weights without Python pickle. No episode data or truth labels.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.with_suffix(".npz")
    np.savez_compressed(ck,**{k:p.detach().cpu().numpy() for k,p in model.state_dict().items()})
    results["weights_sha256"]=hashlib.sha256(ck.read_bytes()).hexdigest()
    results["validation"]=evaluate(model,val,a.length,a.model,a.batch)
    results["unseen_sequence_test"]=evaluate(model,test,a.length,a.model,a.batch)
    results["extreme_ood"]=evaluate(model,ood,a.length,a.model,a.batch)
    results["peak_rss_kib_linux"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results["whole_wall_sec"]=time.perf_counter()-start
    a.out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:results[k] for k in ["model","seed","training_sec","peak_rss_kib_linux","whole_wall_sec"]}),flush=True)
    print("test",results["unseen_sequence_test"]["accuracy_per_tick"],flush=True)

if __name__=="__main__":
    main()
