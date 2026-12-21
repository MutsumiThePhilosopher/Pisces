#!/usr/bin/env python3
"""Development-only fixed cohort summary, paired by world/query/seed.

Never opens independent confirmation files. Read each raw results file once and
retain only small score arrays, hashes and resource metrics.
"""
from __future__ import annotations
import argparse,json,statistics,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

SEEDS=(11,23,47)
VARIANTS={
    "recurrent":("deliberation-query-recurrent-2k","K8"),
    "shallow":("deliberation-shallow-2k","K0"),
    "ff":("deliberation-ff-2k","K8"),
    "idle":("deliberation-idle-2k","elapsed16_K4"),
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_run(root,variant,seed):
    prefix,primary=VARIANTS[variant]
    d=root/f"{prefix}-s{seed}"
    man=json.loads((d/"manifest.json").read_text())
    if man["training_steps"]!=2000 or man["weights_sha256"]!=sha(d/"weights.npz"):
        raise ValueError(f"incomplete/invalid frozen run {d}")
    raw=json.loads((d/"develop.json").read_text())
    out={}
    for k,v in raw.items():
        score=v["scores"][primary]
        ctrls={n:{"accuracy":s["accuracy"],"world_accuracy":s["world_accuracy"],
                  "distinguishing_accuracy":s["distinguishing_accuracy"],"distinguishing_n":s["distinguishing_n"]}
               for n,s in v["scores"].items()}
        # Raw output predictions and labels already stored in per-run evidence.
        # Compute anti-shortcut conditional world-grouped accuracy separately.
        pred=np.asarray(score["predictions"]);truth=np.asarray(score["labels"])
        mask=np.asarray([[bool(t.get("distinguishing")) for t in ss] for ss in v["strata"]])
        antin=np.sum(mask,-1)
        antim=np.divide(((pred==truth)&mask).sum(-1),antin,out=np.zeros(len(mask),float),where=antin>0)
        out[k]={"config":v["config"],"world_ids":v["world_ids"],
                "dataset_hash":v["dataset_hash"],"label_hash":hashlib.sha256(truth.astype("<i8").tobytes()).hexdigest(),
                "primary":primary,"accuracy":score["accuracy"],"world_accuracy":score["world_accuracy"],
                "B1_last_accuracy":v["B1_last_accuracy"],"ctrls":ctrls,
                "anti_world_accuracy":[float(x) if n else None for x,n in zip(antim,antin)],
                "anti_world_n":int((antin>0).sum()),"anti_query_n":int(antin.sum()),
                "all_questions_correct":score["all_questions_correct"],
                "nll":score["nll"],"brier":score["brier"],"distinguishing_accuracy":score["distinguishing_accuracy"]}
    return {"seed":seed,"variant":variant,"weights_sha256":man["weights_sha256"],
            "train_cpu_s":man["train_cpu_s"],"train_wall_s":man["train_wall_s"],"peak_rss_kib":man["maxrss_kib"],
            "resources":man["model_resources"],"query_compute":man["single_query_measured_compute"],
            "data_digest":man["data_digest"],"scores":out}


def dist(x):
    return {"seed_values":[float(v) for v in x],"mean":float(np.mean(x)),
            "sample_seed_std":float(np.std(x,ddof=1)) if len(x)>1 else None}


def paired_diff(a,b,seed=307433,n=2000):
    """Crossed world/seed paired bootstrap; resample seed and shared world index."""
    x=np.asarray(a)-np.asarray(b);rng=np.random.default_rng(seed)
    if x.ndim!=2 or not x.size:raise ValueError("paired shape")
    u=np.empty(n)
    for j in range(n):
        iseed=rng.integers(0,x.shape[0],x.shape[0])
        iw=rng.integers(0,x.shape[1],x.shape[1])
        u[j]=x[iseed[:,None],iw].mean()
    return {"mean":float(x.mean()),"seed_means":x.mean(1).tolist(),
            "seed_and_world_bootstrap95":[float(v) for v in np.quantile(u,[.025,.975])],
            "independent_training_seeds":x.shape[0],"worlds_shared_between_seeds":x.shape[1],
            "resamples":n}


def check_same(a,b):
    for field in ("world_ids","dataset_hash","label_hash"):
        if a[field]!=b[field]:
            raise ValueError(f"not paired {field}")


def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--allow-partial",action="store_true");a=p.parse_args()
    runs=defaultdict(list)
    for variant,(prefix,_) in VARIANTS.items():
        for seed in SEEDS:
            if (a.results/f"{prefix}-s{seed}"/"develop.json").exists():
                runs[variant].append(load_run(a.results,variant,seed))
            elif not a.allow_partial:raise ValueError(f"missing {variant} {seed}")
    out={"scope":"development only; no confirm or architecture selection from OOD/TRANSFER",
         "variants":{}, "paired":{}}
    for name,group in runs.items():
        s={"seeds":[r["seed"] for r in group],
           "train_cpu_s":dist([r["train_cpu_s"] for r in group]),
           "peak_rss_kib":dist([r["peak_rss_kib"] for r in group]),
           "resource":group[0]["resources"],"per_config":{}}
        for key in group[0]["scores"]:
            ss=[r["scores"][key] for r in group]
            s["per_config"][key]={"accuracy":dist([v["accuracy"] for v in ss]),
                "B1":dist([v["B1_last_accuracy"] for v in ss]),
                "anti_accuracy":dist([v["distinguishing_accuracy"] for v in ss if v["distinguishing_accuracy"] is not None]) if ss[0]["distinguishing_accuracy"] is not None else None,
                "anti_world_n":ss[0]["anti_world_n"],"anti_query_n":ss[0]["anti_query_n"],
                "all_questions_correct":dist([v["all_questions_correct"] for v in ss])}
        out["variants"][name]=s
    rec=runs.get("recurrent",[])
    if rec:
        for key in rec[0]["scores"]:
            rs=[r["scores"][key] for r in rec]
            diff={"same_model_K8_minus_K0":paired_diff([x["world_accuracy"] for x in rs],[x["ctrls"]["K0"]["world_accuracy"] for x in rs])}
            for name in ("shallow","ff"):
                alt=runs.get(name,[])
                common=sorted(set(r["seed"] for r in rec)&set(r["seed"] for r in alt))
                if not common:continue
                rr=[next(r for r in rec if r["seed"]==s)["scores"][key] for s in common]
                bb=[next(r for r in alt if r["seed"]==s)["scores"][key] for s in common]
                for x,y in zip(rr,bb):check_same(x,y)
                diff[f"K8_minus_{name}"]=paired_diff([x["world_accuracy"] for x in rr],[x["world_accuracy"] for x in bb])
            out["paired"][key]=diff
    idle=runs.get("idle",[])
    if idle:
        out["idle_primary"]={}
        for key in idle[0]["scores"]:
            ss=[r["scores"][key] for r in idle]
            a1=[r["world_accuracy"] for r in ss]
            b1=[r["ctrls"]["elapsed16_clock_only"]["world_accuracy"] for r in ss]
            out["idle_primary"][key]=paired_diff(a1,b1)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for key in ("F02_4_0","F04_4_32","F05_4_0","D02_4_0","D03_4_0"):
        print(key,{v:round(s["per_config"][key]["accuracy"]["mean"]*100,2) for v,s in out["variants"].items()})
        print({k:round(v["mean"]*100,2) for k,v in out["paired"].get(key,{}).items()})
if __name__=="__main__":main()
