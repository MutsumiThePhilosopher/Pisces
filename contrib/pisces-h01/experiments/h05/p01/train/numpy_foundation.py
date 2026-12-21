"""NumPy-only GRU/LSTM/static/no-state BPTT with multi-query after encoding.
Fallback when CPU Torch isn't available; versioned separately from Torch experiment.
"""
from __future__ import annotations
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.numpy_baselines import Core,load_core,sigmoid,state_resources,EVENT_DIM,NCLASS
from p01_data import sample_history,sample_queries,paired_history,B1

def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make_batch(namespace,seeds,c):
    if namespace not in ("train","dev"):raise ValueError("development only")
    fam,ent,dist=c
    rows=[sample_history(namespace,int(i),fam,ent,distractors=dist) for i in seeds]
    length=max(len(h.events) for h,t in rows)
    x=np.zeros((len(rows),length,EVENT_DIM),np.float32)
    m=np.zeros(x.shape[:2],bool)
    for i,(h,t) in enumerate(rows):x[i,:len(h.events)]=h.events;m[i,:len(h.events)]=True
    return rows,x,m

def observe_cache(m,s,x):
    p=m.params;kind=m.kind
    if kind=="stateless":return {},()
    if kind=="static":
        z=np.tanh(x@p["W"]+p["b"])
        return {"h":s["h"]+z,"n":s["n"]+1},(x,z)
    h=s["h"];xe=np.concatenate((x,np.zeros((len(x),1),np.float32)),axis=1)
    if kind=="gru":
        z=sigmoid(xe@p["Wz"]+h@p["Uz"]+p["bz"])
        r=sigmoid(xe@p["Wr"]+h@p["Ur"]+p["br"])
        n=np.tanh(xe@p["Wn"]+(r*h)@p["Un"]+p["bn"])
        return {"h":(1-z)*h+z*n},(xe,h,z,r,n)
    a=xe@p["W"]+h@p["U"]+p["b"]
    i,f,o=[sigmoid(v) for v in np.split(a[:,:3*m.hidden],3,axis=1)]
    n=np.tanh(a[:,3*m.hidden:])
    c=f*s["c"]+i*n
    return {"h":o*np.tanh(c),"c":c},(xe,h,s["c"],i,f,o,n,c)

def encode(m,x,mask,cache=False,prefix=None):
    s=m.initialize(batch=len(x)); cs=[]
    n=x.shape[1] if prefix is None else min(prefix,x.shape[1])
    for t in range(n):
        if cache:sn,c=observe_cache(m,s,x[:,t]);cs.append(c)
        else:sn=m.observe(s,x[:,t])
        s={k:np.where(mask[:,t,None],v,s[k]) for k,v in sn.items()}
    return s,cs

def queries(rows,seeds,n):
    # Sole caller must invoke this only after history is encoded.
    qq=[sample_queries(h,t,int(seed),n) for (h,t),seed in zip(rows,seeds)]
    return np.stack([a.features for a in qq]),np.stack([a.labels for a in qq]),[a.strata for a in qq]

def predict(m,s,q,disable=False):
    b,n,d=q.shape
    qf=q.reshape(b*n,d)
    ss={k:np.repeat(v,n,axis=0) for k,v in s.items()}
    z=m.begin_query(ss,qf,disable_read=disable)
    return np.asarray(m.readout(z)).reshape(b,n,-1)

def read_loss_grad(m,s,q,y,cs,mask):
    """Actual multi-query CE backward through head and every observed write."""
    p=m.params;b,n,d=q.shape
    qf=q.reshape(b*n,d);yf=y.reshape(-1)
    ss={k:np.repeat(v,n,axis=0) for k,v in s.items()}
    feat=m.read_features(ss,qf)
    h1=np.concatenate((feat,qf),axis=1)
    h2=np.tanh(h1@p["W1"]+p["b1"])
    logits=h2@p["W2"]+p["b2"]
    probs=np.exp(logits-logits.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
    loss=float(-np.log(np.maximum(probs[np.arange(len(yf)),yf],1e-12)).mean())
    dlog=probs.copy();dlog[np.arange(len(yf)),yf]-=1;dlog/=len(yf)
    g={k:np.zeros_like(v) for k,v in p.items()}
    g["W2"]=h2.T@dlog;g["b2"]=dlog.sum(0)
    a2=(dlog@p["W2"].T)*(1-h2*h2)
    g["W1"]=h1.T@a2;g["b1"]=a2.sum(0)
    u=(a2@p["W1"].T)[:,:m.hidden].reshape(b,n,m.hidden).sum(1)
    dx=np.zeros((b,mask.shape[1],EVENT_DIM),np.float32)
    if m.kind=="stateless":return loss,logits.reshape(b,n,-1),g,dx
    if m.kind=="static":
        u=u/np.maximum(s["n"],1)
        for t in reversed(range(len(cs))):
            x,z=cs[t]
            a=u*(1-z*z)*mask[:,t,None]
            g["W"]+=x.T@a;g["b"]+=a.sum(0);dx[:,t]=a@p["W"].T
        return loss,logits.reshape(b,n,-1),g,dx
    dh=u;dc=np.zeros_like(dh)
    for t in reversed(range(len(cs))):
        mt=mask[:,t,None]
        if m.kind=="gru":
            x,h,z,r,v=cs[t]
            u=dh*mt
            bypass=dh*(~mt)
            dn=u*z;dz=u*(v-h);dh=u*(1-z)+bypass
            an=dn*(1-v*v)
            g["Wn"]+=x.T@an;g["Un"]+=(r*h).T@an;g["bn"]+=an.sum(0)
            rh=an@p["Un"].T;dr=rh*h;dh+=rh*r
            ar=dr*r*(1-r)
            g["Wr"]+=x.T@ar;g["Ur"]+=h.T@ar;g["br"]+=ar.sum(0)
            dh+=ar@p["Ur"].T
            az=dz*z*(1-z)
            g["Wz"]+=x.T@az;g["Uz"]+=h.T@az;g["bz"]+=az.sum(0)
            dh+=az@p["Uz"].T
            dx[:,t]=(an@p["Wn"].T+ar@p["Wr"].T+az@p["Wz"].T)[:,:EVENT_DIM]
        else:
            x,h,prev,i,f,o,nv,c=cs[t]
            u=dh*mt;h_bypass=dh*(~mt);c_bypass=dc*(~mt)
            tanhc=np.tanh(c)
            do=u*tanhc
            cgrad=dc*mt+u*o*(1-tanhc*tanhc)
            di=cgrad*nv;df=cgrad*prev;dn=cgrad*i
            a=np.concatenate((di*i*(1-i),df*f*(1-f),do*o*(1-o),dn*(1-nv*nv)),axis=1)
            g["W"]+=x.T@a;g["U"]+=h.T@a;g["b"]+=a.sum(0)
            dh=a@p["U"].T+h_bypass;dc=cgrad*f+c_bypass
            dx[:,t]=(a@p["W"].T)[:,:EVENT_DIM]
    return loss,logits.reshape(b,n,-1),g,dx

def adam(params,grad,mom,vel,step,lr):
    gn=np.sqrt(sum(float((v*v).sum()) for v in grad.values()))
    if not np.isfinite(gn):raise ValueError("nonfinite gradient")
    clip=min(1.,1./max(gn,1e-8))
    for k,p in params.items():
        g=grad[k]*clip
        mom[k]=.9*mom[k]+.1*g
        vel[k]=.999*vel[k]+.001*g*g
        mh=mom[k]/(1-.9**step);vh=vel[k]/(1-.999**step)
        p-=lr*(mh/(np.sqrt(vh)+1e-8)+1e-4*p)

def acc(logit,y):return float((logit.argmax(-1)==y).mean())
def metrics(logit,y,strata):
    z=np.exp(logit-logit.max(-1,keepdims=True));z/=z.sum(-1,keepdims=True)
    pred=logit.argmax(-1);ok=pred==y
    nl=np.asarray([[bool(v["nonlast"]) for v in ss] for ss in strata])
    return {"worlds":len(y),"questions":int(y.size),"accuracy":float(ok.mean()),"nonlast":float(ok[nl].mean()) if nl.any() else None,
            "nonlast_n":int(nl.sum()),"exact_world":float(ok.all(-1).mean()),
            "nll":float(-np.log(np.take_along_axis(z,y[...,None],-1).clip(min=1e-12)).mean()),
            "brier":float(np.square(z-np.eye(NCLASS,dtype=np.float32)[y]).sum(-1).mean()),
            "predictions":pred.tolist(),"truth":y.tolist(),"world_accuracy":ok.mean(-1).tolist()}

def evaluate(m,c,n_worlds,nquery,start):
    rows,x,mask=make_batch("dev",range(start,start+n_worlds),c)
    s,_=encode(m,x,mask)
    q,y,strata=queries(rows,range(start+100000,start+100000+n_worlds),nquery)
    z=predict(m,s,q);zero=predict(m,m.initialize(batch=len(rows)),q)
    f,_=encode(m,x,mask,prefix=1);freeze=predict(m,f,q)
    xa=np.zeros_like(x);cy=[];recency=[]
    for i,(h,t) in enumerate(rows):
        x2,_=paired_history(h,q[i,0]);xa[i,:len(x2)]=x2
        cy.append([paired_history(h,q[i,j])[1] for j in range(nquery)])
        recency.append([B1(h.events,q[i,j]) for j in range(nquery)])
    s2,_=encode(m,xa,mask)
    zp=predict(m,s2,q);cy=np.asarray(cy)
    distinct=y!=cy
    both=(z.argmax(-1)==y)&(zp.argmax(-1)==cy)&distinct
    d=hashlib.sha256(x.tobytes()+mask.tobytes()+q.tobytes()+y.tobytes()).hexdigest()
    return {"config":c,"primary":metrics(z,y,strata),"zero":metrics(zero,y,strata),"frozen_prefix1":metrics(freeze,y,strata),
            "paired":metrics(zp,cy,strata),"pair_both_distinct":float(both.sum()/max(1,distinct.sum())),
            "pair_changed_distinct":float(((z.argmax(-1)!=zp.argmax(-1))&distinct).sum()/max(1,distinct.sum())),
            "recency_last":float((np.asarray(recency)==y).mean()),"world_ids":[h.world for h,_ in rows],"strata":strata,"hash":d}

def save(m,opt,step,out):
    m.save(out/"last.weights.npz")
    g={a+"::"+k:v for a,vs in zip(("mom","vel"),opt) for k,v in vs.items()}
    np.savez(out/"last.optim.npz",**g)
    (out/"resume.json").write_text(json.dumps({"step":step,"model_sha256":hashfile(out/"last.weights.npz"),
                  "opt_sha256":hashfile(out/"last.optim.npz")},indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=("gru","lstm","static","stateless"),default="gru")
    p.add_argument("--hidden",type=int,default=64);p.add_argument("--read-hidden",type=int,default=64)
    p.add_argument("--steps",type=int,default=100);p.add_argument("--seed",type=int,default=11)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--nqueries",type=int,default=4)
    p.add_argument("--family",choices=("F01","F02","F03","F04"),default="F02")
    p.add_argument("--entities",type=int,default=2);p.add_argument("--distractors",type=int,default=0)
    p.add_argument("--mix",choices=("single","basic","interference"),default="single")
    p.add_argument("--fixed128",action="store_true")
    p.add_argument("--lr",type=float,default=.004);p.add_argument("--report",type=int,default=100)
    p.add_argument("--dev-n",type=int,default=64);p.add_argument("--seconds",type=float,default=120)
    p.add_argument("--dev-full",action="store_true")
    p.add_argument("--out",required=True);p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 2<=a.nqueries<=8 or not 1<=a.batch<=128 or a.steps<1:raise ValueError("budget")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if not a.resume:
        if (out/"progress.jsonl").exists():raise ValueError("output exists")
        m=Core(a.kind,a.hidden,a.read_hidden,a.seed)
        mm={k:np.zeros_like(v) for k,v in m.params.items()}
        vv={k:np.zeros_like(v) for k,v in m.params.items()};start=0
    else:
        meta=json.loads((out/"resume.json").read_text());start=meta["step"]
        old=json.loads((out/"manifest-000000.json").read_text())["args"]
        for k in ("kind","hidden","read_hidden","seed","batch","nqueries","family","entities","distractors","mix","fixed128","lr"):
            if old[k]!=vars(a)[k]:raise ValueError("resume config "+k)
        if hashfile(out/"last.weights.npz")!=meta["model_sha256"] or hashfile(out/"last.optim.npz")!=meta["opt_sha256"]:raise ValueError("resume digest")
        m=load_core(out/"last.weights.npz")
        with np.load(out/"last.optim.npz",allow_pickle=False) as z:
            mm={k:z["mom::"+k].copy() for k in m.params}
            vv={k:z["vel::"+k].copy() for k in m.params}
    manifest={"args":vars(a),"numpy":np.__version__,"engine":"manual numpy GRU/LSTM BPTT",
              "resources":state_resources(m),"source_sha256":{str(x.relative_to(ROOT)):hashfile(x) for x in (ROOT/"p01_schema.py",ROOT/"p01_data.py",ROOT/"models/numpy_baselines.py",Path(__file__).resolve())},
              "namespace":"train/dev only","no_gpu":True}
    (out/f"manifest-{start:06}.json").write_text(json.dumps(manifest,indent=2))
    t0=time.perf_counter();cpu0=time.process_time();total=0;running=0.;step_done=start
    cfg0=(a.family,a.entities,a.distractors)
    cfgs=[("F01",1,0),("F02",2,0),("F02",4,0),("F03",2,0),("F03",4,0),("F04",4,4)]
    if a.mix=="interference":cfgs += [("F04",4,16),("F04",4,32),("F02",8,0)]
    for step in range(start,a.steps):
        if time.perf_counter()-t0>=a.seconds:break
        c=cfg0 if a.mix=="single" else cfgs[step%len(cfgs)]
        if a.fixed128:seeds=[900000+((step*a.batch+i)%128) for i in range(a.batch)]
        else:seeds=[1000000+step*a.batch+i for i in range(a.batch)]
        tstep=time.perf_counter()
        rows,x,mask=make_batch("train",seeds,c)
        s,cs=encode(m,x,mask,cache=True)
        q,y,strata=queries(rows,[i+70_000_000 for i in seeds],a.nqueries)
        loss,z,g,dx=read_loss_grad(m,s,q,y,cs,mask)
        adam(m.params,g,mm,vv,step+1,a.lr)
        step_done=step+1;total+=len(rows);running+=loss*len(rows)
        if step==start or step_done%a.report==0 or step_done==a.steps:
            if a.fixed128:
                rr,xx,ms=make_batch("train",range(900000,900128),c)
                fs,_=encode(m,xx,ms)
                fq,fy,_=queries(rr,range(70_900_000,70_900_128),a.nqueries)
                fit=acc(predict(m,fs,fq),fy)
            else:fit=None
            cfgs_dev=([("F01",1,0),("F02",2,0),("F02",4,0),("F03",2,0),("F03",4,0),("F04",4,0),("F04",4,4),("F04",4,16),("F04",4,32),("F02",8,0)] if a.dev_full else [c])
            dev=[evaluate(m,z,a.dev_n,a.nqueries,20_000_000+i*100_000) for i,z in enumerate(cfgs_dev)]
            rec={"step":step_done,"train_ce":loss,"train_batch_accuracy":acc(z,y) if isinstance(z,np.ndarray) else None,
                 "running_loss":running/total,"fit_fixed128":fit,"sampled_worlds_this_run":total,
                 "grad_param_norm":{k:float(np.linalg.norm(v)) for k,v in g.items()},"grad_history_l2":np.linalg.norm(dx,axis=(0,2)).tolist(),
                 "train_hash":hashlib.sha256(x.tobytes()+mask.tobytes()+q.tobytes()+y.tobytes()).hexdigest(),
                 "dev":dev,"wall_s":time.perf_counter()-t0,"cpu_s":time.process_time()-cpu0,"last_report_step_s":time.perf_counter()-tstep,
                 "rss_peak_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            with (out/"progress.jsonl").open("a") as f:f.write(json.dumps(rec,allow_nan=False)+"\n")
            save(m,(mm,vv),step_done,out)
            print(json.dumps({"step":step_done,"fit":fit,"dev":[(d["config"],round(d["primary"]["accuracy"],4),round(d["recency_last"],4)) for d in dev],"wall":round(rec["wall_s"],2)}),flush=True)
    if step_done>start:save(m,(mm,vv),step_done,out)
    (out/"exit.json").write_text(json.dumps({"step":step_done,"requested":a.steps,"sampled_worlds":total,"wall_s":time.perf_counter()-t0,"cpu_s":time.process_time()-cpu0,"rss_peak_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
if __name__=="__main__":main()
