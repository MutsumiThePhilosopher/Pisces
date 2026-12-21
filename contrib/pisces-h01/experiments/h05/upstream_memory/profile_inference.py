#!/usr/bin/env python3
import argparse,json,resource,statistics,time
from pathlib import Path
import numpy as np
import torch
from probe_cells import Probe, make_history, make_query,store_bytes,digest
parser=argparse.ArgumentParser()
parser.add_argument('--family',required=True,choices=['cmm','plastic'])
parser.add_argument('--kind',required=True,choices=['full','base','ext'])
parser.add_argument('--seed',type=int,default=101)
parser.add_argument('--out',type=Path,required=True)
a=parser.parse_args()
torch.set_num_threads(2);torch.set_num_interop_threads(1)
torch.manual_seed(a.seed)
m=Probe(a.family,a.kind);m.eval()
path=Path('confirm')/f'{a.family}_{a.kind}_{a.seed}.weights.npz'
with np.load(path,allow_pickle=False) as z:
 sd=m.state_dict();assert set(z.files)==set(sd)
 m.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files},strict=True)
rng=np.random.default_rng(10503)
times=[];enc=[];dec=[];batch=32;n=40
with torch.inference_mode():
 for i in range(n+5):
  history,values=make_history(rng,batch,8,True)
  t0=time.perf_counter()
  state=m.encode(history);t1=time.perf_counter()
  # generate query after encoding; exclude generator runtime in model timing
  q,g,_=make_query(rng,values)
  t2=time.perf_counter(); logits,new_state=m.readout(state,q);t3=time.perf_counter()
  assert torch.isfinite(logits).all()
  if i>=5: enc.append(t1-t0);dec.append(t3-t2);times.append(t1-t0+t3-t2)
r={"family":a.family,"kind":a.kind,"seed":a.seed,"model_sha256":digest(path),
   "batch_size":batch,"history_events":int(len(history)),"measurements":n,"warmup":5,
   "complete_forward_seconds":times,"encode_seconds":enc,"readout_seconds":dec,
   "median_batch_seconds":statistics.median(times),"median_episode_amortized_seconds":statistics.median(times)/batch,
   "state_bytes_per_episode":store_bytes(state),"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
   "device":"cpu","threads":2,"scope":"custom complete 13-event recall episode + single query, torch inference mode, shared host"}
a.out.write_text(json.dumps(r,indent=2));print(a.family,a.kind,r['median_batch_seconds'],r['state_bytes_per_episode'])
