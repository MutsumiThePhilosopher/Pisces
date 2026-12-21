"""Diagnostic exact verification: learned root Matrix batch vs incremental bridge."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"numpy_backup")]
from matrix_adapter import load_core
from p01_data import sample_history,sample_queries
from run_closed import CONDITIONS,seed_for

def main():
    freeze=json.loads((ROOT/"prereg/numpy_B5_freeze.json").read_text())
    rows=[]
    for cand in freeze["candidates"]:
        p=ROOT/cand["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==cand["sha256"]
        for f,e,d in CONDITIONS[:4]:
            a=load_core(p);h,t=sample_history("diagnostic",seed_for(928316,f,"history"),f,entities=e,distractors=d)
            state=a.initialize()
            for ev in h.events:state=a.observe(state,ev)
            native,_=a.model.encode(h.events[None,:,:])
            q=sample_queries(h,t,seed_for(928316,f,"question"),n=1).features[0]
            native_logits=a.model.read(native,q[None,None,:])[0,0]
            bridged_logits=a.readout(a.begin_query(state,q))
            rows.append({"training_seed":cand["seed"],"family":f,"model_sha256":cand["sha256"],"events":len(h.events),
                         "state_exact":bool(np.array_equal(native,state["M"])),"logits_exact":bool(np.array_equal(native_logits,bridged_logits)),
                         "state_max_abs_error":float(np.max(abs(native-state["M"]))),"logit_max_abs_error":float(np.max(abs(native_logits-bridged_logits)))})
    result={"status":"PASS" if all(r["state_exact"] and r["logits_exact"] for r in rows) else "FAIL","cases":len(rows),
            "scope":"diagnostic parity test, not accuracy or independent confirmation","rows":rows}
    (Path(__file__).with_name("diagnostic")/"learned-matrix-parity.json").write_text(json.dumps(result,indent=2));print(result)
    return int(result["status"]!="PASS")
if __name__=="__main__":raise SystemExit(main())
