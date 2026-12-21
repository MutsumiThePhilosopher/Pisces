"""Development-only failure localization on a frozen custom fast matrix.
No optimizer, no blind seed, no upstream/production calls.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from p01.train.fast_adaptation import make_model,load_weights,model_digest,array,encode,query_arrays,read_all
from p01.env.plastic_support import sample_support
from p01_schema import decode_event,decode_query

def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--worlds",type=int,default=64)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m=make_model("fast");load_weights(m,a.checkpoint/"weights.npz");m.eval();weights=model_digest(m)
    rows=[]
    with torch.inference_mode():
        for mode in ("association","affine"):
            worlds=[sample_support("dev",int(s),mode,8) for s in np.random.default_rng(0xD941).integers(2**31-1,size=a.worlds)]
            old=encode(m,worlds,"old");after=encode(m,worlds,"support",old)
            qs=query_arrays(worlds,np.random.default_rng(0xD942))
            q=qs["q"];oldp=read_all(m,old,q).argmax(-1).numpy();newp=read_all(m,after,q).argmax(-1).numpy()
            for i,w in enumerate(worlds):
                key=m._event_key(array(w.old))
                qkey=m._query_key(q[i])
                # Align by visible context and action; this is evaluator-only geometry.
                oldqs={decode_query(qi.numpy())["actions"][0]:j for j,qi in enumerate(q[i]) if qs["strata"][i,j]=="old"}
                newqs={decode_query(qi.numpy())["actions"][0]:j for j,qi in enumerate(q[i]) if qs["strata"][i,j]!="old"}
                sims_same=[];sims_other=[];same_context_alignment=[]
                for k,e in enumerate(w.old):
                    action=decode_event(e)["action"];j0=oldqs[action]
                    same_context_alignment.append(float(torch.dot(key[k],qkey[j0])))
                    sims_same.append(float(torch.dot(key[k],qkey[newqs[action]])))
                    sims_other.extend(float(torch.dot(key[k],qkey[newqs[b]])) for b in newqs if b!=action)
                # Trace the actual gates and state writes in support. Use an independent old state copy.
                s={"P":old["P"][i:i+1].clone()}
                gates=[]
                for x in w.support:
                    f=decode_event(x)
                    xt=array(x).unsqueeze(0);k=m._event_key(xt);prior=m._effective(s,k)
                    inp=torch.cat([xt,prior],-1)
                    g=float(torch.sigmoid(m.write(inp)).item());forget=float((.1*torch.sigmoid(m.forget(inp))).item())
                    nexts=m.observe(s,xt)
                    category="distractor" if f["op"]=="DISTRACTOR" else ("new_context" if f["entity"]==w.new_context else "irrelevant_rule_context")
                    gates.append({"category":category,"write":g,"forget":forget,"delta_P_norm":float((nexts["P"]-s["P"]).norm())})
                    s=nexts
                # Reproduce exact independently encoded final P before reporting.
                assert torch.allclose(s["P"],after["P"][i:i+1],atol=2e-6,rtol=2e-6)
                oldmask=qs["strata"][i]=="old";newmask=~oldmask
                y=qs["y_after"][i];bb=oldp[i];aa=newp[i]
                features_before=m.read_features({"P":old["P"][i:i+1].expand(len(q[i]),-1,-1)},q[i])
                features_after=m.read_features({"P":after["P"][i:i+1].expand(len(q[i]),-1,-1)},q[i])
                delta=(features_after-features_before).norm(dim=1).numpy()
                rows.append({"mode":mode,"world":w.source_group,
                    "key_alignment_same_context_action":same_context_alignment,
                    "key_cosine_different_context_same_action":sims_same,
                    "key_cosine_different_context_other_action":sims_other,
                    "old_before_correct":int((bb[oldmask]==y[oldmask]).sum()),
                    "old_after_correct":int((aa[oldmask]==y[oldmask]).sum()),
                    "old_correct_retained":int(((bb==y)&(aa==y)&oldmask).sum()),
                    "new_after_correct":int((aa[newmask]==y[newmask]).sum()),
                    "old_query_latent_read_delta":delta[oldmask].tolist(),
                    "new_query_latent_read_delta":delta[newmask].tolist(),
                    "gates":gates})
    assert model_digest(m)==weights
    a.out.write_text(json.dumps({"rows":rows,"slow_weights_fixed":weights,"scope":"fixed dev-only failure localization; no blind seed"},indent=2))
    for f in ("association","affine"):
        rr=[r for r in rows if r["mode"]==f]
        print(f,{k:float(np.mean([x for r in rr for x in r[k]])) for k in ("key_alignment_same_context_action","key_cosine_different_context_same_action","key_cosine_different_context_other_action","old_query_latent_read_delta","new_query_latent_read_delta")})
if __name__=="__main__":main()
