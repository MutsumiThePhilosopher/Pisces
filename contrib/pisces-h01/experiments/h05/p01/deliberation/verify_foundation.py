"""Compatibility/reproducibility audit of the advanced adapter, no training."""
import argparse,torch,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import load_core,replicate_state
from models.deliberation import DeliberationModel
from train.foundation import sample_batch, encode, query_batch, Config
from deliberation.run import benchmark_query
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint",type=Path);p.add_argument("--profile",action="store_true");a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(5)
    base=load_core(a.checkpoint)
    m=DeliberationModel(base,hidden=base.read_hidden,kind="recurrent")
    tot=0;mx=0.;exact=True
    with torch.no_grad():
        for cfg in (Config("F01",1),Config("F02",4),Config("F04",4,32),Config("F05",4),Config("D03",4)):
            rows,x,mask=sample_batch("dev",range(18800,18808),cfg)
            s=encode(base,x,mask)
            q,y,_=query_batch(rows,range(218800,218808),4)
            ss=replicate_state(s,4);q=q.reshape(-1,44)
            z0=base.readout_tensor(ss,q);z1=m.readout_tensor(ss,q,0)
            mx=max(mx,float((z0-z1).abs().max()))
            exact=exact and bool(torch.equal(z0.argmax(-1),z1.argmax(-1)))
            tot+=len(z0)
    out={"source_checkpoint_sha256":hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
         "checkpoint":str(a.checkpoint),"queries":tot,"max_abs_logit_diff":mx,"argmax_exact":exact,
         "scope":"compatibility only, no training, no capability claim","resources":m.resource_counts()}
    if a.profile:
        with torch.no_grad():
            rows,x,mask=sample_batch("dev",[18800],Config("F05",4));s=encode(base,x,mask);q,_,_=query_batch(rows,[218800],1)
            q=q[:,0]
        ff=DeliberationModel(base,hidden=base.read_hidden,kind="ff")
        out["recurrent_profile"]=benchmark_query(m,s,q)
        out["ff_profile"]=benchmark_query(ff,s,q)
        out["profile_scope"]="untrained deliberation head, same foundation, latency/operations only"
        out["ff_resources"]=ff.resource_counts()
    print(json.dumps(out,indent=2));assert exact and mx<1e-5
