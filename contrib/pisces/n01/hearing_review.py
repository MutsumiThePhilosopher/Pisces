"""Paired by book. Only summarize sealed decisions and capture statistics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def score(row):
    return row.get("right",0)-row.get("wrong",0)-row.get("unsupported",0)


def compare(report):
    methods = {}
    for label,stats in report["metrics"].items():
        if sorted(stats["by_book"])!=list("012345"):
            raise ValueError("incomplete book split")
        totals = stats["total"]
        per_book = [score(stats["by_book"][str(k)]) for k in range(6)]
        if sum(totals.values())!=72 or sum(per_book)!=score(totals):
            raise ValueError("incomplete test")
        methods[label] = dict(score=score(totals),books=per_book,
                              **{k:score(items[label]) for k,items in report["controls"].items()})
    pick = np.random.default_rng(94061).integers(0,6,size=(10000,6))
    paired = {}
    for mode in ("audio","reference"):
        base = np.array(methods[mode+"-bound"]["books"])
        for key,item in methods.items():
            if key.startswith(mode+"-") and key!=mode+"-bound":
                gap = base-np.array(item["books"])
                paired[key] = dict(delta=gap.tolist(),mean=float(gap.mean()),
                                   interval=np.quantile(gap[pick].mean(1),[.025,.975]).tolist())
    return dict(methods=methods,paired=paired)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def run(args):
    records = json.loads(args.capture.read_bytes())
    matches = {digest(path):path for mode in ("audio","reference")
               for path in args.observations.glob("*-"+mode+".json")}
    result = {}
    for label,where in (("holdout",args.held),("new",args.new)):
        data = json.loads(where.read_bytes())
        items = [r for r in records["items"] if r["split"]==label]
        if (data["split"]!=label or data["manifest"]["params"]!=records["weights"]
                or data["manifest"]["encoder"]!=records["worker"]
                or len(items)!=12 or not all(r["sha256"] in data["receipt"]["materials"] for r in items)):
            raise ValueError("inconsistent listening or decision")
        capture = {}
        for mode in ("audio","reference"):
            rows = sorted((row for row in items if row["mode"]==mode),key=lambda row:row["book"])
            if [r["book"] for r in rows]!=list(range(6)):
                raise ValueError("missing book")
            windows = [json.loads(matches[r["sha256"]].read_bytes())["windows"] for r in rows]
            capture[mode] = dict(windows=windows,over=sum(n>80 for n in windows),
                                 wall_s=sum(r["seconds"] for r in rows),
                                 peak_kib=max(r["peak"] for r in rows),
                                 frames=sum(r["frames"] or 0 for r in rows))
        result[label] = dict(decisions=digest(where),capture=capture,**compare(data))
    return dict(source=digest(Path(__file__)),record=digest(args.capture),sections=result)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for k in ("capture","observations","held","new"):
        cli.add_argument(k,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
