"""Can a small, separately supervised decoder recover each version?

Hold group identity out of each fit and exclude the entire group from the
reference. Report this as a diagnostic, not a behavior of the model.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from .closed import permutation


def diagnostic(values):
    n = len(values)
    if n<8 or n%4:
        raise ValueError("requires multiple complete groups")
    x = values[np.argsort(permutation(n))].astype("d")
    y = np.tile(np.array([[-1,-1],[-1,1],[1,-1],[1,1]]),(n//4,1))
    z = x.reshape(n,-1)
    delta = y.T@z/n
    directions = delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1.e-12)
    summaries = {}
    for k,r in (("flat",z),("pooled",x.mean(1))):
        pred = np.zeros((n,2))
        for g in range(n//4):
            test = np.arange(n)//4==g
            a = r[~test].mean(0)
            train = r[~test]-a
            gram = train@train.T
            coef = np.linalg.solve(gram+np.eye(len(gram))*max(1.e-10,.01*np.trace(gram)/len(gram)),y[~test])
            pred[test] = ((r[test]-a)@train.T)@coef
        correct = (pred>0)==(y>0)
        summaries[k] = dict(correct_each=correct.sum(0).tolist(),both=int(correct.all(1).sum()),
                            changes_both=int(correct[y[:,0]!=y[:,1]].all(1).sum()),
                            known_groups=n//4-1)
    norm = x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
    gram = norm@norm.transpose(0,2,1)
    off = ~np.eye(x.shape[1],dtype=bool)
    diversity = np.median(x.shape[1]**2/np.sum(gram**2,(1,2)))
    return dict(n=n,state_diagnostics=summaries,earlier_vs_later_cosine=float(directions[0]@directions[1]),
                median_slot_similarity=float(np.median(gram[:,off])),
                median_slot_participation_ratio=float(diversity))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("states",type=Path,nargs="+")
    args = cli.parse_args()
    print(json.dumps({s.stem:diagnostic(load_file(s)["state"]) for s in args.states},indent=2,allow_nan=False))
