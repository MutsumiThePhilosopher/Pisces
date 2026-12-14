"""Diagnostic only: extra labelled reader. No checkpoint writes or language calls."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .closed import permutation


def contrast(x,axis):
    # [held name, old day, new day, features]. Other day kept fixed in each pair.
    y = np.moveaxis(x,axis,1)
    labels = np.array([0,1])[None,:,None]
    hit,rank,offset,amplitude = [],[],[],[]
    for i in range(len(x)):
        reference = np.delete(y,i,0)
        neg,pos = reference.mean((0,2))
        direction = pos-neg
        l2 = np.linalg.norm(direction)
        if not l2:
            raise ValueError("no direction to read")
        test = y[i:i+1]
        score = (test-.5*(neg+pos))@(direction/l2)
        hit.append((score>0)==labels)
        rank.append(score[:,1]>score[:,0])
        offset.append(abs(score.mean(1)))
        amplitude.append(score[:,1]-score[:,0])
    matches = np.concatenate(hit)
    return dict(single=int(matches.sum()),pairs=int(matches.all(1).sum()),
                ordering=int(np.concatenate(rank).sum()),pairs_total=len(x)*2,
                separation=float(np.median(amplitude)),offset=float(np.median(offset)))


def audit(path):
    data = load_file(path)["state"].astype("d")
    if len(data)%4:
        raise ValueError("not a full trial")
    x = data[np.argsort(permutation(len(data)))].reshape(-1,2,2,*data.shape[1:])
    result = {}
    for key,f in (("all",x.reshape(*x.shape[:3],-1)),("mean",x.mean(-2))):
        baseline = f.mean((0,1,2),keepdims=True)
        shared = f.mean((1,2),keepdims=True)
        first = f.mean(2,keepdims=True)-shared
        last = f.mean(1,keepdims=True)-shared
        remainder = f-shared-first-last
        total = np.mean((f-baseline)**2)
        result[key] = dict(old=contrast(f,1),current=contrast(f,2),fractions={
            name:float(np.mean(a*a)/total) for name,a in zip(
                ["name_and_wording","earlier","later","interaction"],[shared-baseline,first,last,remainder])})
    return dict(diagnostic="leave one group out; independent labels from other histories, never a policy score",
                groups=len(x),analysis=result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    print(json.dumps(audit(p.parse_args().file),indent=2,allow_nan=False))
