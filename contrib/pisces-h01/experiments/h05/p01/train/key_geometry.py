"""Offline analytic model geometry only: no world generator or confirm data, no training."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p01_schema import event,query
def nrm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
def analyze(path):
    with np.load(path,allow_pickle=False) as z:
        e=z["entity_key.weight"];K=z["K.weight"];b=z["K.bias"];Q=z["Q.weight"];qb=z["Q.bias"]
        def ek(x):return nrm(x[:,10:26]@e.T+.1*(x@K.T+b))
        def qk(q):return nrm(q[:,4:20]@e.T+.1*(q@Q.T+qb))
        X=np.stack([event("SET",a,value=1,elapsed=1) for a in range(16)])
        X2=np.stack([event("SET",a,value=2,elapsed=1) for a in range(16)])
        XR=np.stack([event("REVISE",a,value=1,elapsed=1) for a in range(16)])
        XL=np.stack([event("LINK",a,object=(a+1)%16,relation=0,elapsed=1) for a in range(16)])
        XL2=np.stack([event("LINK",a,object=(a+1)%16,relation=1,elapsed=1) for a in range(16)])
        q=np.stack([query("VALUE",a) for a in range(16)])
        A,B=ek(X),qk(q);off=~np.eye(16,dtype=bool)
        dots=A@A.T; qread=B@A.T
        return {"model_sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),"key_dim":A.shape[1],
            "canonical_key_rank":int(np.linalg.matrix_rank(A)),
            "distinct_entity_offdiag_abs_mean":float(np.mean(np.abs(dots[off]))),
            "distinct_entity_offdiag_abs_max":float(np.max(np.abs(dots[off]))),
            "same_entity_set_value_cos":float(np.mean(np.sum(A*ek(X2),axis=1))),
            "same_entity_revise_cos":float(np.mean(np.sum(A*ek(XR),axis=1))),
            "same_entity_link_cos":float(np.mean(np.sum(A*ek(XL),axis=1))),
            "same_entity_link_relation_cos":float(np.mean(np.sum(ek(XL)*ek(XL2),axis=1))),
            "same_entity_query_write_cos":float(np.mean(np.diag(qread))),
            "offtarget_query_write_abs_mean":float(np.mean(np.abs(qread[off])))}
def main():
    p=ROOT/"results"/"foundation"/"stress";result={}
    for kind in ("matrix","matrix8"):
        for seed in (11,23,47):
            path=ROOT/"results"/"foundation"/f"{kind}-{seed}"/"last.weights.npz"
            result[f"{kind}-{seed}"]=analyze(path)
    (p/"key_geometry.json").write_text(json.dumps(result,indent=2))
    for name,a in result.items():print(name,a["canonical_key_rank"],round(a["distinct_entity_offdiag_abs_mean"],4),round(a["same_entity_link_cos"],4),round(a["same_entity_query_write_cos"],4),round(a["offtarget_query_write_abs_mean"],4))
if __name__=="__main__":main()
