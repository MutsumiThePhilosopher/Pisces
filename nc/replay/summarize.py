"""Human-readable summary from unmodified raw result files."""
import csv,json,statistics
from pathlib import Path
import numpy as np
P=Path("results");seeds=(11,23,47); kinds=("gru","lstm","static","stateless","gru_ff4")
families=("delay","relation","dynamic","twohop")
rs={(k,s):json.loads((P/f"{k}-s{s}.json").read_text()) for k in kinds for s in seeds}
supp=json.loads((P/"supplemental.json").read_text())
def mean(v):return float(statistics.mean(v))
def percent(v):return f"{100*v:.2f}%"
with (P/"accuracy_per_seed.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["kind","seed","family","control","accuracy","brier","nll","n"])
    for (k,s),r in rs.items():
        for fam,v in r["results"]["by_family"].items():
            for c,a in v["controls"].items():w.writerow([k,s,fam,c,a["accuracy"],a["brier"],a["nll"],a["n"]])
# Cluster bootstrap resamples worlds as paired across seeds, then resamples model seeds.
manifest=json.loads((P/"manifest.json").read_text()); labels=np.array(manifest["test_labels"])
idxs={f:np.array([i for i,v in enumerate(manifest["test_case_ids"]) if v.split(":")[1]==f]) for f in families}
def boot(kind,f,changed,base,otherkind=None):
    otherkind=otherkind or kind; ids=idxs[f]; y=labels[ids]
    a=np.array([(np.array(rs[(kind,s)]["results"]["by_family"][f]["controls"][changed]["predicted"])==y) for s in seeds],dtype=float)
    b=np.array([(np.array(rs[(otherkind,s)]["results"]["by_family"][f]["controls"][base]["predicted"])==y) for s in seeds],dtype=float)
    d=a-b; rng=np.random.default_rng(20112)
    bootvals=[float(d[rng.integers(3,size=3)][:,rng.integers(len(ids),size=len(ids))].mean()) for _ in range(2000)]
    return {"delta":float(d.mean()),"per_seed":d.mean(1).tolist(),"bootstrap_p025_p975":np.quantile(bootvals,[.025,.975]).tolist()}
comparison={k:{f:boot(k,f,"ticks4","ticks0") for f in families} for k in ("gru","lstm")}
comparison["gru_vs_equal_mac_ff"]={f:boot("gru",f,"ticks4","ticks0","gru_ff4") for f in families}
(P/"paired_comparisons.json").write_text(json.dumps(comparison,indent=2))
lines=["# Frozen main benchmark results","",
"All values below means across the 3 independently trained seeds, each evaluated on the same 128 held-out worlds per family. Four-way chance 25%; no oracle-best tick selection.",
"", "| model | parameters | state B | MACs @0/@4 | mean train seconds | max process RSS MiB |", "|---|---:|---:|---:|---:|---:|"]
for k in kinds:
    r=rs[(k,11)]; lines.append(f"| {k} | {r['parameters']} | {r['results']['state_bytes']} | {r['macs']['0']}/{r['macs']['4']} | {mean([rs[k,s]['train_wall_s'] for s in seeds]):.2f} | {max(rs[k,s]['maxrss_kib_process'] for s in seeds)/1024:.1f} |")
lines += ["","RSS is running process high-water (all models in one sequential process), not per-model isolated peak. One CPU thread. MACs analytical, exclude nonlinearities and data movement; timings (actual, single episode, 16 evaluations) in raw files. Equal-MAC FF has a similar operation budget to GRU4 but more weights, not simultaneously parameter matched.","",
"| family / model | 0 tick | 1 tick | 2 tick | 4 tick | 8 tick | zero | frozen after 4 | shuffled |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for f in families:
    for k in kinds:
        x=[percent(mean([rs[k,s]['results']['by_family'][f]['controls'][c]['accuracy'] for s in seeds])) for c in ("ticks0","ticks1","ticks2","ticks4","ticks8","zero","freeze_after_4","shuffle_coords")]
        lines.append(f"| {f} / {k} | "+" | ".join(x)+" |")
lines += ["","## Fixed comparisons and bootstrapped descriptive intervals",
           "", "| comparison | family | delta points | seed deltas | 95% paired bootstrap interval |", "|---|---|---:|---|---|"]
for k,fv in comparison.items():
    for f,a in fv.items(): lines.append(f"| {k} | {f} | {100*a['delta']:.2f} | "+", ".join(f"{100*x:.2f}" for x in a["per_seed"])+" | "+", ".join(f"{100*x:.2f}" for x in a["bootstrap_p025_p975"])+" |")
lines += ["","## History causal controls", "", "| model | same current query / distinct history both accurate | changed prediction | cf accurate |", "|---|---:|---:|---:|"]
for k in kinds:
    lines.append(f"| {k} | "+" | ".join(percent(mean([rs[k,s]['results']['paired_counterfactual'][c] for s in seeds])) for c in ("both_correct","changed_prediction","cf_accuracy"))+" |")
lines += ["","Counterfactual shifts all visible state assignments by +1 mod4, literal same query and valid history. No-state baseline cannot get both right. Base histories, counterfactual labels and outputs logged as individual predictions.", "",
"## Secondary fixed-clock and interference controls (post-registration, no tuning)",
"Externally held elapsed=4 while varying tick count. Learned core uses integer/clamped elapsed buckets, so different tick counts still change per-tick dt; this doesn't establish exact elapsed integration. Learned no-input ticks mutate state; freeze and clock-only controls. Extra unrelated facts pertain to distinct hash-bucket names, generated without consulting target or query and preserving true answer.",
"", "| family / model | fixed elapsed 4 ticks0 | ticks4 | ticks8 | clock-only4 | +4 unrelated | +16 unrelated | +32 unrelated |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
for f in families:
    for k in ("gru","lstm","static"):
        ex=[percent(mean([supp["all"][f"{k}-s{s}"]["per_family"][f][c]["accuracy"] for s in seeds])) for c in ("fixedelapsed4_ticks0","fixedelapsed4_ticks4","fixedelapsed4_ticks8","clock_only_4","extra_unrelated_4","extra_unrelated_16","extra_unrelated_32")]
        lines.append(f"| {f} / {k} | "+" | ".join(ex)+" |")
lines += ["","## Two-hop distinguishing subset","Only **"+str(len(supp["twohop_nontrivial_indices"]))+" / 128** test worlds have different one-hop versus two-hop label; accuracy on other worlds cannot distinguish these computations. Also, hop=2 feature was deliberately unseen in training (zero-shot new-query feature), imposing input-dimension extrapolation; not broad cross-environment migration.",
"", "| model | original ticks0 | original ticks4 | original ticks8 |", "|---|---:|---:|---:|"]
for k in kinds:
    ex=[percent(mean([supp["all"][f"{k}-s{s}"]["per_family"]["twohop_nontrivial"][c]["accuracy"] for s in seeds])) for c in ("original_ticks0","original_ticks4","original_ticks8")]
    lines.append(f"| {k} | "+" | ".join(ex)+" |")
lines += ["","## Conclusion", 
"**FAIL** preregistered latent multi-step gain: mean GRU two-hop 38.54% at 0, 40.10% at 4, 40.36% at 8; no +5pp improvement vs 0 and FF control. One-hop relation gains 5.99pp at 4, but same task family, and confidence interval/transfer limits retained. LSTM two-hop fixed4 does not improve over 0. Dynamic prediction at ~chance across models: FAIL, not reason to increase internal ticks or add architecture names.",
"**PARTIAL** actual state memory: state interventions/paired histories change outputs and correctness; recurrent state yields above chance delay accuracy but reliability is low. Gradient to history write including earliest event is nonzero (raw first_step_gradient_norms, per_event_gradient_l2_after_train_at_4_ticks), proving connected optimization rather than adequate recall. No claims of PS-06/08/09 completion.",
"静态结构化编码不是自然语言模型；未测试否定、真实改写语义、开放语言、严格真实听力和无源码代码规划。Baseline frozen-weight state writing is not Plastic CTM or long-term matrix learning. N05/N06 upstream mechanisms tracked separately. Stated isolation relies on separate runner; this module alone is not enforcement proof."]
(P/"SUMMARY.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[:12]))
