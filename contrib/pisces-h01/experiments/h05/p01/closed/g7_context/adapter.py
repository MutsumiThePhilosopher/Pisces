"""Strict numeric bridge for the exact trained custom factorized fast-weight core.
No generator, training or evaluator module imported. Does not replace learned math.
"""
from pathlib import Path
import sys, types, importlib.util
import numpy as np
import torch

# Original locked source remains byte-identical; package aliases resolve only pinned
# flattened module dependencies in the trusted staging dir.
def _load(name, path, package=False):
    if package:
        m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m;return m
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
here=Path(__file__).resolve().parent
# Host reads original exact files; worker reads only staged copies.
src=here if (here/"context_fast.py").is_file() else here.parents[1]/"p01/models"
if src==here and "p01.models.custom_fast" not in sys.modules:
    _load("p01",src,True);_load("p01.models",src,True)
    _load("p01.models.custom_fast",src/"custom_fast.py")
if src==here and "p01.models.context_fast" not in sys.modules:
    _load("p01.models.context_fast",src/"context_fast.py")
from p01.models.context_fast import ContextFastCore

class Bridge:
    def __init__(self,core):self.native=core
    def initialize(self,seed=0):return self.native.initialize(seed=seed)
    def observe(self,s,x):return self.native.observe(s,torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(1,-1).copy()))
    def feedback(self,s,x):return self.observe(s,x)
    def advance(self,s,elapsed_active_time,tick_budget):return self.native.advance(s,elapsed_active_time,tick_budget)
    def checkpoint(self,s):return self.native.checkpoint(s)
    def restore(self,x):return self.native.restore(x)
    def begin_query(self,s,q):
        w=self.native.begin_query(s,torch.from_numpy(np.asarray(q,dtype=np.float32).reshape(1,-1).copy()))
        return {"persistent":s,**w}
    def think(self,w,k):
        a=self.native.think({"q":w["q"],"r":w["r"]},k)
        return {"persistent":w["persistent"],**a}
    def readout(self,w):return self.native.readout_tensor({"q":w["q"],"r":w["r"]}).detach().cpu().numpy()
    def export_query_state(self,w):
        flatten={"p_"+k:v for k,v in w["persistent"].items()}
        flatten.update(q=w["q"],r=w["r"])
        return {k:v.detach().cpu().numpy().copy() for k,v in flatten.items()}
def load_core(path):
    core=ContextFastCore();template=core.state_dict()
    # Equivalent validated numeric NPZ reader to original fast_adaptation.load_weights.
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(template):raise ValueError("weight keys")
        d={}
        for k,t in template.items():
            a=z[k]
            if a.dtype!=t.detach().cpu().numpy().dtype or a.shape!=tuple(t.shape) or not np.isfinite(a).all():raise ValueError("weight schema:"+k)
            d[k]=torch.from_numpy(a.copy())
    core.load_state_dict(d,strict=True);core.eval();torch.set_num_threads(1)
    if src==here and any(k.startswith(("p01.env","p01.train")) for k in sys.modules):raise RuntimeError("forbidden evaluator/training dependency")
    return Bridge(core)
