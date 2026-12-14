"""Compare concurrent actions over the same interleaving, keeping trials paired."""
import argparse
import json
from pathlib import Path

import numpy as np

from .backbone import file_id


def same(x,y):
    for field in ("program","sources","seed","split","n"):
        if x[field]!=y[field]:
            raise ValueError("unmatched cases or actor")
    for record in (x,y):
        if len(record["trials"])!=record["n"]:
            raise ValueError("incomplete run")
        record["speaker"]["base"].pop("load_s",None)
    if x["speaker"]!=y["speaker"]:
        raise ValueError("semantic worker changed")
    for a,b in zip(x["trials"],y["trials"],strict=True):
        if list(a)!=list(b):
            raise ValueError("different order")
        for arm in a:
            if not a[arm]["safe"] or not b[arm]["safe"]:
                raise ValueError("invalid action")
            for k in ("layer","kind","expected","active","changed","invalidated"):
                if a[arm][k]!=b[arm][k]:
                    raise ValueError("episode changed")


def compare(x,y):
    same(x,y)
    rng = np.random.default_rng(5849)
    data = {}
    for name in ("interrupt","overlap","serial"):
        live = [(a[name],b[name]) for a,b in zip(x["trials"],y["trials"],strict=True) if a[name]["active"]]
        classes = {a["kind"] for a,_ in live}
        groups = {"all":live,"revision":[r for r in live if r[0]["changed"]]}
        groups.update({k:[r for r in live if r[0]["kind"]==k] for k in sorted(classes)})
        results = {}
        for label,pairs in groups.items():
            item = dict(n=len(pairs))
            mask = rng.integers(0,len(pairs),size=(10000,len(pairs)))
            for k in ("joint","effect","language","initial_ok","provisional","opened","input_ms","detach_ms"):
                if any(a[k] is None or b[k] is None for a,b in pairs):
                    continue
                v = np.array([[a[k],b[k]] for a,b in pairs],dtype=float)
                delta = v[:,1]-v[:,0]
                base = dict(mean=float(delta.mean()),
                            interval=np.quantile(delta[mask].mean(1),[.025,.975]).tolist())
                if k.endswith("_ms"):
                    base.update(medians=np.median(v,0).tolist())
                else:
                    base.update(counts=v.sum(0).astype(int).tolist(),
                                plus=int((delta>0).sum()),minus=int((delta<0).sum()))
                item[k] = base
            results[label] = item
        data[name] = results
    return data


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("before",type=Path)
    cli.add_argument("after",type=Path)
    args = cli.parse_args()
    results = compare(json.loads(args.before.read_bytes()),json.loads(args.after.read_bytes()))
    print(json.dumps(dict(comparison=file_id(__file__),base=file_id(args.before),
                          amended=file_id(args.after),results=results),indent=2,allow_nan=False))
