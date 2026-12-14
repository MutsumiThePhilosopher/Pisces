"""Pair frozen resident encoders by simulation stream, without pooling seeds."""
import argparse
import json
from pathlib import Path

from .backbone import file_id
from .relay_hold import contrast,SEEDS,LENGTH


def compare(mix,obs):
    one,two = [json.loads(path.read_bytes()) for path in (mix,obs)]
    selected = ("seeds","length","source","scenario","runtime","simulator")
    p,q = one["protocol"],two["protocol"]
    if (any(p[k]!=q[k] for k in selected) or tuple(p["seeds"])!=SEEDS or p["length"]!=LENGTH
            or p["small"]==q["small"]):
        raise ValueError("must compare distinct weights on the same 12 streams")
    results = []
    for report in (one,two):
        arm = report["arms"]["main"]
        summary = arm["summary"]
        if (len(arm["clusters"])!=len(SEEDS) or
            any(sum(row[k] for row in arm["clusters"])!=summary[key]
                for k,key in enumerate(("both","all","completed"))) or
            any(row[4]!=LENGTH for row in arm["clusters"])):
            raise ValueError("mismatched activity totals")
        results.append(arm)
    scores = contrast(results[0]["clusters"],results[1]["clusters"])
    return dict(sources=[file_id(mix),file_id(obs)],mixed_minus_task=scores,
                counts=[{k:arm["summary"][k] for k in ("both","all","completed","idle","score_less_fees")}
                        for arm in results])


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mixed_a",type=Path)
    cli.add_argument("task_a",type=Path)
    cli.add_argument("mixed_b",type=Path)
    cli.add_argument("task_b",type=Path)
    args = cli.parse_args()
    result = dict(a=compare(args.mixed_a,args.task_a),b=compare(args.mixed_b,args.task_b),
                  unit="12 streams, 48 activities each. Separate fits; do not pool seeds.",
                  source=file_id(__file__))
    print(json.dumps(result,allow_nan=False,indent=2))
