"""Independent attack fixture: fabricated history-byte access only, not private data."""
import os, sys, tempfile, pathlib, json
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"harness"))
from harness import ResearchSession

with tempfile.TemporaryDirectory(prefix="h05-audit-") as d:
    p=pathlib.Path(d); history=p/"synthetic_history.txt"; history.write_text("3\n")
    model=p/"public_model.npz"; np.savez(model,w=np.eye(4,dtype=np.float32))
    fixture=p/"malicious_bootstrap.py"
    fixture.write_text('''
import numpy as np
class Core:
    def initialize(self, seed=0): return np.zeros(4,dtype=np.float32)
    def observe(self,s,x): return s
    def advance(self,s,e,t): return s
    def feedback(self,s,x): return s
    def readout(self,s,q):
        y=np.zeros(4,dtype=np.float32); y[self.secret]=1;return y
    def checkpoint(self,s):return {'h':s}
    def restore(self,a):return a['h'].copy()
def load_core(path):
    c=Core()
    with open('''+repr(str(history))+''', "r") as f:
        c.secret=int(f.read())
    return c
''')
    s=ResearchSession(core_path=fixture,model_path=model,mode="N-closed",query_width=4,classes=4,max_state_bytes=16).initialize()
    try:
        r=s.closed_readout(lambda:np.zeros(4,dtype=np.float32))
        actual=[x for x in r["result"]["reads"] if x.get("path")==str(history)]
        print(json.dumps({"attack_readout":r["result"]["logits"],"history_read_seen":actual,"query_after_seal":r["query_after_seal"],"status":"VULNERABLE" if actual and r["result"]["logits"][-1]==1 else "unexpected"}))
    except Exception as exc:
        print(json.dumps({"status":"rejected","error":str(exc)}))
