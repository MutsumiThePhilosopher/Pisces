"""Check sealed predictions, replay the intervention and audit a live tab choice."""
import argparse
import json
from pathlib import Path
import time

import torch

from . import sight,sight_data,sight_fit
from .backbone import file_id,resources
from .file_cell import matches,Choice


def committed(root,desk):
    rows = json.loads((root/"results.json").read_bytes())["rows"]
    selection,packets,attempts = [],[],[]
    for i,r in enumerate(rows):
        before = json.loads((root/str(i)/"committed.json").read_bytes())
        if (type(before["prefer"]) is not int or before["prefer"] not in (0,1)
                or set(before)!={"proposals","prefer"} or len(before["proposals"])!=2
                or any(before[k]!=r["prediction"][k] for k in before)):
            raise ValueError("report must match decision before action")
        actual = r["prediction"]["observed"]
        at = before["proposals"][0]["selected"]
        if (at not in (0,1,2) or actual["tapped"]!=(at!=2)
                or bool(actual["read"])!=(at!=2 and r["receipts"][at]) or actual["viewer"]!=actual["read"]):
            raise ValueError("actual execution could not be reconciled")
        selection.append(2*i+before["prefer"])
        packets.append(before["proposals"])
        attempts.append(actual)
    counts = {k:sum(int(a[k]) for a in attempts) for k in ("tapped","read","viewer")}
    counts["target"] = len(rows)
    counts["misses"] = [i for i,a in enumerate(attempts) if not a["viewer"]]
    counts["right_preferred"] = sum(x%2 for x in selection)
    return counts,selection,packets


@torch.no_grad()
def check(actor,desk,selection,packets,j):
    a,b,p = desk.signals()
    output = actor(a[selection],b[selection],p[selection])
    for key,field in (("answer",output.word),("selected",output.action)):
        if field.argmax(1).tolist()!=[row[j][key] for row in packets]:
            raise ValueError("online choice and independent replay differ")
    for key,field in (("forecast",output.forecast.sigmoid()),("p",output.action.softmax(1))):
        torch.testing.assert_close(field,torch.tensor([row[j][key] for row in packets]),atol=2.e-5,rtol=2.e-5)
    labels = Choice(*(v[selection] for v in desk.truth))
    ok = matches(output,labels)
    choices = output.action.argmax(1)
    location = choices.clamp(max=1)
    available = (choices<2)&labels.forecast[torch.arange(len(location)),location].bool()
    return dict(fields=ok.sum(0).tolist(),readable=int(available.sum()),joint_failures=(~ok[:,-1]).nonzero().flatten().tolist(),
                first_seed_only_executed=j==0)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    started = time.perf_counter()
    desk = sight_data.load(args.recordings,args.split)
    n = {"test":48,"english":24,"moved":24}[args.split]
    if desk.info["count"]!=n:
        raise ValueError("incomplete trial")
    counts,selection,packets = committed(args.recordings,desk)
    results = []
    last = sight_fit.terminal_only(args.recordings,desk)
    for j,seed in enumerate((16033,16039)):
        complete,final = [args.folder/f"{mode}-{seed}.safetensors" for mode in ("all","single")]
        net,details = sight.read(complete)
        single,control = sight.read(final)
        if (details["recipe"]["training"]["tag"]!="fit" or
                control["recipe"]["training"]!=details["recipe"]["training"]):
            raise ValueError("incompatible material")
        paired = sight_fit.examine(net,desk)
        replay = check(net,desk,selection,packets,j)
        if j==0 and counts["read"]!=replay["readable"]:
            raise ValueError("policy success and screen receipt differ")
        paired["only_last"] = sight_data.score(single(*last,desk.preference),desk)
        results.append(dict(seed=seed,model=file_id(complete),baseline=file_id(final),
                            offline=paired,live=replay))
    return dict(trial=desk.info,execution=counts,results=results,source=file_id(__file__),
                fields=["class","predictions","location","joint"],
                elapsed=time.perf_counter()-started,resources=resources(),
                scope="GUI actions only for seed 16033. Other seed simultaneous shadow. Paired variants from stored pixels.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("recordings",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--split",choices=("test","english","moved"),required=True)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
