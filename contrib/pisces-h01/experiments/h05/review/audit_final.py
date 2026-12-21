"""Independent final check: no testing of upstream internet, no data modification."""
import json, pathlib, sys, time, hashlib
import numpy as np
import torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"harness"));sys.path.insert(0,str(ROOT/"baselines"))
from harness import ResearchSession
from data import history,score_query,dataset,arrays,TRANSFER
from core import load_core,encode_history
torch.set_num_threads(1);torch.set_num_interop_threads(1)
model=ROOT/"baselines/results/gru-s11.npz"; core=ROOT/"baselines/core.py"
def state_case(seed,alternate=False):
    sess=ResearchSession(core_path=core,model_path=model,mode="N-closed",scope="audit",max_state_bytes=256).initialize()
    seal=sess.prepare_closed(ticks=4,elapsed=4)
    history_start=time.time_ns()
    h,t=history(seed,"test","delay",18)
    # alternate world changes every substantive visible assignment by +1 mod4;
    # test current query remains exactly equal.
    if alternate:
        t.states={k:(v+1)%4 for k,v in t.states.items()}
        for x in h.events:
            if x[0] or x[8]:x[25:29]=np.roll(x[25:29],1)
    with torch.no_grad():
        for e in h.events:sess.observe(e)
    box={}
    def query():
        c=score_query(h,t,seed)
        box["q"],box["expected"]=c.query,c.expected
        return c.query
    r=sess.closed_readout(query,ticks=4,elapsed=4)
    with torch.no_grad():
        x=sess.core.readout(sess.core.advance(sess.state,4,4),box["q"])
    assert np.allclose(x,r["result"]["logits"],atol=1e-6)
    assert r["protocol"]==["boot","sealed","state","state_ready","query","result"]
    assert r["sealed"]["sealed_wall_ns"] <= history_start <= r["checkpoint_sent_wall_ns"]
    assert r["query_after_seal"] and len(r["dependencies"])>=1
    assert r["sealed"]["probes"]["native_open"]["errno"]==1
    assert r["sealed"]["probes"]["native_socket"]["errno"]==1
    stages=[x for x in r["result"]["reads"] if x["phase"] in ("sealed_restore","sealed_query")]
    assert not stages, stages
    assert not any("data.py" in x["path"] for x in r["result"]["reads"] if x["event"]=="open")
    return {"query":box["q"].tolist(),"expected":box["expected"],"logits":r["result"]["logits"],"prediction":int(np.argmax(x)),"state_bytes":r["sealed"]["state_bytes"],"model_and_dep_hash":{"model":r["model_sha256"],"deps":r["dependencies"]},"protocol":r["protocol"],"closed_after_state_reads":stages,"bootstrap_read_count":len(r["result"]["reads"]),"timing":{"history_start":history_start,"seal":r["sealed"]["sealed_wall_ns"],"state":r["sealed"]["restored_wall_ns"],"query_start":r["query_started_wall_ns"],"query_complete":r["query_generated_wall_ns"]},"host_closed_logits_max_err":float(np.max(np.abs(x-r["result"]["logits"])))}
rows=[state_case(9841,alt) for alt in (False,True)]
assert rows[0]["query"]==rows[1]["query"] and rows[0]["expected"]!=rows[1]["expected"]

# Independently calculate transfer nontrivial target subset, no post-hoc new weights.
cases=dataset("test",128,18,True); X,Q,y=arrays(cases); X=torch.as_tensor(X);Q=torch.as_tensor(Q)
idx=[]
for i,c in enumerate(cases):
    if c.history.family!=TRANSFER:continue
    seed=int(c.history.world.rsplit(":",1)[1]);_,tr=history(seed,"test",TRANSFER,18)
    # reconstruct public subject from query onehot in this synthetic dataset
    a=next(k for k in tr.names if int.from_bytes(hashlib.sha256(k.encode()).digest()[:8],"big")%8==np.argmax(c.query[9:17]))
    if tr.states[tr.links[a]]!=c.expected:idx.append(i)
ref=json.load(open(ROOT/"baselines/results/supplemental.json"))
assert idx==ref["twohop_nontrivial_indices"]
fixed={}
with torch.no_grad():
 for seed in (11,23,47):
    model=load_core(ROOT/f"baselines/results/gru-s{seed}.npz")
    h=encode_history(model,X); vals={}
    for ticks in (0,1,2,4,8):
        pred=model.readout_tensor(model.advance(h,4,ticks),Q).argmax(-1).numpy()
        accuracy=float((pred[idx]==y[idx]).mean()); vals[str(ticks)]=accuracy
        expected=ref["all"][f"gru-s{seed}"]["per_family"]["twohop_nontrivial"][f"fixedelapsed4_ticks{ticks}"]["accuracy"]
        assert accuracy==expected,(accuracy,expected)
    fixed[seed]=vals
print(json.dumps({"closed_pair":rows,"fixed_elapsed_nontrivial_transfer":{"n":len(idx),"accuracy_by_seed":fixed},"status":"passed independent protocol and metric reproduction"},indent=2))
