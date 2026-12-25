"""Independently seeded easier delay diagnostic, preserving first benchmark."""
from pathlib import Path
import hashlib,json,time,resource
import numpy as np
import torch
import torch.nn.functional as F
from core import NeuralCore,encode_history
from schema import encode,bucket,D
from run import scores,seed_all,sha,state_bytes

def make(split,n):
    xs=[];qs=[];ys=[];ids=[]
    offset={"train":110,"valid":120,"test":130}[split]
    for i in range(n):
        rng=np.random.default_rng(np.random.SeedSequence([99177001,offset,i]))
        names=[]
        while len(names)<2:
            a=f"diag-{split}-{rng.integers(2**52):013x}"
            if bucket(a) not in [bucket(z) for z in names]: names.append(a)
        x=[];truth={}
        for j in range(8):
            a=names[j] if j<2 else names[int(rng.integers(2))]
            value=int(rng.integers(4)); x.append(encode("set" if j<2 else "correct",a,value=value,elapsed=int(rng.integers(1,6))))
            truth[a]=value
        # Future question sampler is separate, run after history.
        qr=np.random.default_rng(np.random.SeedSequence([99177002,offset,i]))
        query=names[int(qr.integers(2))]
        qs.append(encode("state",query));xs.append(np.stack(x));ys.append(truth[query]);ids.append(f"diag-{split}:{i}")
    return (torch.tensor(np.stack(xs)),torch.tensor(np.stack(qs)),torch.tensor(ys)),ids

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=Path("results_diagnostic");p.mkdir(exist_ok=True)
    data,ids=make("train",4096);val,vid=make("valid",256);test,tid=make("test",512)
    x,q,y=data;vx,vq,vy=val;tx,tq,ty=test
    xcf=tx.clone();xcf[:,:,25:29]=torch.roll(xcf[:,:,25:29],1,2)
    manifest={"train_n":len(ids),"valid_n":len(vid),"test_n":len(tid),"train_epochs":50,"batch":128,
              "seeds":[11,23,47],"torch":torch.__version__,"protocol":"separate diagnosis, no benchmark retune",
              "hashes":{k:hashlib.sha256(a.numpy().tobytes()+b.numpy().tobytes()+c.numpy().tobytes()).hexdigest() for k,(a,b,c) in zip(("train","valid","test"),(data,val,test))},
              "test_case_ids":tid,"test_gold":ty.tolist()}
    (p/"manifest.json").write_text(json.dumps(manifest,indent=2))
    for seed in (11,23,47):
        seed_all(seed);m=NeuralCore("gru",64,64);opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.0001)
        gen=torch.Generator().manual_seed(seed+888);rng=np.random.default_rng(seed+999)
        st=time.perf_counter(); record=[]
        for epoch in range(50):
            loss_sum=0
            for batch in torch.randperm(len(y),generator=gen).split(128):
                hs=encode_history(m,x[batch]);tick=int(rng.choice((0,1,2,4,8)))
                pred=m.readout_tensor(m.advance(hs,tick,tick),q[batch])
                loss=F.cross_entropy(pred,y[batch]);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                loss_sum+=float(loss.detach())*len(batch)
            with torch.no_grad():
                vl=m.readout_tensor(encode_history(m,vx),vq)
                record.append({"epoch":epoch+1,"loss":loss_sum/len(y),"valid_accuracy":float((vl.argmax(-1)==vy).float().mean())})
        trained=time.perf_counter()-st;m.eval()
        model=p/f"gru-s{seed}.npz";m.save(model)
        with torch.no_grad():
            hs=encode_history(m,tx);hcf=encode_history(m,xcf)
            original=m.readout_tensor(hs,tq);pcf=m.readout_tensor(hcf,tq)
            zero=m.readout_tensor(m.initialize(batch=len(ty)),tq)
            controls={"zero":zero,"ticks0":original,"ticks4":m.readout_tensor(m.advance(hs,4,4),tq),
                      "freeze2":m.readout_tensor(encode_history(m,tx[:,:2]),tq)}
            a=original.argmax(-1);b=pcf.argmax(-1);cy=(ty+1)%4
            result={"seed":seed,"train_wall_s":trained,"train_trace":record,"weights_sha256":sha(model),
                    "rss_process_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "state_bytes":state_bytes({k:v[:1] for k,v in hs.items()}),
                    "controls":{k:scores(v,ty) for k,v in controls.items()},
                    "pair":{"both_correct":float(((a==ty)&(b==cy)).float().mean()),"cf_accuracy":float((b==cy).float().mean()),"changed_prediction":float((a!=b).float().mean()),"cf_predictions":b.tolist()}}
            (p/f"gru-s{seed}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(seed,trained,{k:v["accuracy"] for k,v in result["controls"].items()},result["pair"]["both_correct"],flush=True)
if __name__=="__main__": main()
