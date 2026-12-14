"""Continuous replay on the recorded physical clock, plus isolated controls."""
import json
from pathlib import Path
import time

import torch

from . import crossday_run
from .backbone import file_id,resources
from .crossday import Desk
from .crossday_world import Course
from .relay_run import load,parser


@torch.inference_mode()
def repeat(models,plan,rows,folder,policy):
    engine = Desk(models,len(plan["spans"]),policy)
    world = Course(plan["seed"],plan["ticks"],plan["spans"])
    snapshots = 0
    try:
        for i,record in enumerate(rows):
            if i!=record["tick"]:
                raise ValueError("missing or repeated sample")
            digest = world.step(i,record["now"],engine.process)
            if policy!="active":
                continue
            if (digest!=record["events"] or len(world.outcomes)!=record["finished"]
                    or bool(world.detail)!=record["pending"]):
                raise ValueError(f"different event, selection or receipt at sample {i}")
            if "checkpoint" in record:
                expected = record["checkpoint"]
                other = Desk.resume(models,folder/str(i),expected["index"])
                if (other._report()!=engine._report() or engine._report()!=expected["summary"]
                        or engine._describe()!=other._describe()):
                    raise ValueError("reconstructed desk differs")
                snapshots += 1
        return dict(state=engine._report(),snapshots=snapshots,
                    results=world.summary() if len(rows)==plan["ticks"]+1 else None)
    finally:
        world.close()


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    model = load(args)
    plan = json.loads((args.folder/"protocol.json").read_bytes())
    if plan["sources"]!=crossday_run.source() or plan["observer"]!=model.contract:
        raise ValueError("wrong experiment or model")
    path = args.folder/"samples.jsonl"
    ledger = path.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in ledger if line.endswith(b"\n")]
    if not rows or args.until is not None and not 0<=args.until<len(rows):
        raise ValueError("missing samples")
    if args.until is not None:
        rows = rows[:args.until+1]
    active = repeat(model,plan,rows,args.folder,"active")
    variants = dict(active=active)
    if args.until is None:
        if args.result is None or not active["results"]:
            raise ValueError("need full trajectory and live report")
        report = json.loads(args.result.read_bytes())
        if (report["records"]!=file_id(path) or active["results"]!=report["results"]
                or active["state"]!=report["epochs"][-1]["state"] or report["protocol"]!=plan):
            raise ValueError("cold replay and original measurements differ")
        for version in ("quiet","random","forget","frozen"):
            variants[version] = repeat(model,plan,rows,args.folder,version)
        if (variants["random"]["results"]["all"]["cost"]!=active["results"]["all"]["cost"]
                or variants["random"]["results"]["counters"].get("idle_proposals",0)!=
                   active["results"]["counters"].get("idle_proposals",0)):
            raise ValueError("random comparison did not match query costs")
    return dict(program=file_id(__file__),contract=model.contract,seconds=rows[-1]["now"],
                through=rows[-1]["tick"],records=len(rows),mode=plan["mode"],arms=variants,
                elapsed=time.monotonic()-start,resources=resources(),
                limit="Recorded clock, simulated replay. Only the original wall-clock trial counts as live duration.")


if __name__=="__main__":
    cli = parser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--until",type=int)
    cli.add_argument("--result",type=Path)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
