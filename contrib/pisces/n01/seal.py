"""Three offline roles. This file belongs only to the experiment designer and scorer.

The encoder gets observations only. The later process gets an anonymous
state batch and an independently delivered file of questions only. Each
history and query order is permuted. The score keeper reverses both.
"""
import argparse
import json
from pathlib import Path
from random import Random

from .backbone import file_id
from .event_data import evaluation


def orders(seed,n):
    rng = Random(seed^0x47CC3A9)
    batches = list(range(2*n))
    rng.shuffle(batches)
    cols = [rng.sample(range(6),6) for _ in range(n)]
    return batches,[cols[j//2] for j in batches]


def materialize(split,seed,n):
    if n<=0 or split not in ("dev","test"):
        raise ValueError("invalid split")
    cases = list(evaluation(split,seed,n))
    order,columns = orders(seed,n)
    messages = [cases[j][0].observed() for j in order]
    queries = [[cases[j][1][k].text for k in row] for row,j in zip(columns,order)]
    return cases,messages,queries


def build(folder,split,seed,n):
    if split=="test" and (seed,n)!=(824013,96):
        raise ValueError("fixed final protocol")
    _,messages,queries = materialize(split,seed,n)
    folder.mkdir(mode=0o700,parents=False,exist_ok=False)
    parts = {}
    for name,data in (("arrivals",messages),("later",queries)):
        path = folder/(name+".json")
        path.write_text(json.dumps(data,ensure_ascii=False))
        parts[name] = file_id(path)
    info = dict(suite=split,seed=seed,pairs=n,digests=parts,generator=file_id(__file__),
                experiment=file_id(Path(__file__).with_name("encounters.py")),
                design=file_id(Path(__file__).with_name("event_data.py")))
    (folder/"evaluation.json").write_text(json.dumps(info))
    return info


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--split",choices=("dev","test"),default="dev")
    cli.add_argument("--seed",type=int,default=19081)
    cli.add_argument("--pairs",type=int,default=12)
    args = cli.parse_args()
    print(json.dumps(build(args.folder,args.split,args.seed,args.pairs),indent=2))
