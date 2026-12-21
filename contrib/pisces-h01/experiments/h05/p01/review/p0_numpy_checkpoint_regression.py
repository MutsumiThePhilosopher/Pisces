"""Independent evaluator regression (NumPy inference with exact old GRU tensors).
No training, only old public P0 diagnostic. Gold never enters GRU forward.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
P0=ROOT/'inputs'/'Pisces-H05-P0'/'baselines'
sys.path.insert(0,str(P0))
from schema import encode,bucket
def data():
 xs=[];qs=[];ys=[]
 for i in range(512):
  rng=np.random.default_rng(np.random.SeedSequence([99177001,130,i])); names=[]
  while len(names)<2:
   a=f"diag-test-{rng.integers(2**52):013x}"
   if bucket(a) not in [bucket(z) for z in names]:names.append(a)
  events=[]; truth={}
  for j in range(8):
   a=names[j] if j<2 else names[int(rng.integers(2))]
   v=int(rng.integers(4));events.append(encode("set" if j<2 else "correct",a,value=v,elapsed=int(rng.integers(1,6))));truth[a]=v
  q=names[int(np.random.default_rng(np.random.SeedSequence([99177002,130,i])).integers(2))]
  xs.append(events);qs.append(encode("state",q));ys.append(truth[q])
 return np.asarray(xs,np.float32),np.asarray(qs,np.float32),np.asarray(ys,np.int64)
def sigmoid(x):return 1/(1+np.exp(-x))
def gru(w,x,q):
 h=np.zeros((len(x),64),np.float32)
 for t in range(x.shape[1]):
  ir,iz,in_=np.split(x[:,t]@w["cell.weight_ih"].T+w["cell.bias_ih"],3,axis=-1)
  hr,hz,hn=np.split(h@w["cell.weight_hh"].T+w["cell.bias_hh"],3,axis=-1)
  r,z=sigmoid(ir+hr),sigmoid(iz+hz);n=np.tanh(in_+r*hn);h=(1-z)*n+z*h
 a=np.tanh(np.concatenate((h,q),axis=-1)@w["head.0.weight"].T+w["head.0.bias"])
 return a@w["head.2.weight"].T+w["head.2.bias"]
def main():
 x,q,y=data();p=P0/'results_diagnostic';m=json.loads((p/'manifest.json').read_text())
 data_sha=hashlib.sha256(x.tobytes()+q.tobytes()+y.tobytes()).hexdigest()
 assert data_sha==m['hashes']['test'] and y.tolist()==m['test_gold']; last=x[:,-1,25:29].argmax(-1)
 rows=[]
 for seed in [11,23,47]:
  fn=p/f'gru-s{seed}.npz';w=np.load(fn,allow_pickle=False);old=json.loads((p/f'gru-s{seed}.json').read_text());assert hashlib.sha256(fn.read_bytes()).hexdigest()==old['weights_sha256']
  pred=gru(w,x,q).argmax(-1); oldpred=np.asarray(old['controls']['ticks0']['predicted']);rows.append({'seed':seed,'n':len(y),'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean()),'match_recorded_predictions':int((pred==oldpred).sum()),'predictions':pred.tolist()})
 result={'data_sha256':data_sha,'last_value_correct':int((last==y).sum()),'last_value_accuracy':float((last==y).mean()),'rows':rows,'mean_accuracy':float(np.mean([r['accuracy'] for r in rows])),'note':'Forward-only independent NumPy inference from original GRU checkpoint. Old test regression, not P0.1 confirm.'}
 (ROOT/'results'/'p0_numpy_checkpoint_regression.json').write_text(json.dumps(result,indent=2));print({**result,'rows':[{k:v for k,v in r.items() if k!='predictions'} for r in rows]})
if __name__=='__main__':main()
