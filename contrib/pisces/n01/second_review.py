"""Audit observation order, blind live choices, paired replays and real effects."""
import argparse
import json
from pathlib import Path
import time

import torch

from . import second,second_data,sight
from .backbone import file_id,resources
from .file_cell import matches,select


def protocol(root,model):
    rows = json.loads((root/"results.json").read_bytes())["rows"]
    selection,request,values,live,delays = [],[],[],[],[]
    actual = dict(tapped=0,read=0,viewer=0,misses=[])
    for i,r in enumerate(rows):
        path = root/str(i)
        decision = json.loads((path/"request.json").read_bytes())
        commit = json.loads((path/"committed.json").read_bytes())
        sent = r["prediction"]
        origin = commit["start"]
        if (decision!=commit["demand"] or decision["model"]!=model or decision["bytes"]!=128
                or type(decision["requested"])!=bool or decision["requested"]!=(decision["value"]>second.PRICE)
                or not (origin+r["early"][1]<=decision["ended"]<=origin+r["delayed"][0]
                        <=origin+r["delayed"][1]<=commit["offered"])):
            raise ValueError("observation order or checkpoint mismatch")
        if (type(commit["prefer"]) is not int or commit["prefer"] not in (0,1)
                or len(commit["proposals"])!=1 or {k:v for k,v in sent.items() if k!="observed"}!=commit):
            raise ValueError("decision and receipt differ")
        observed = sent["observed"]
        proposal = commit["proposals"][0]
        index = proposal["selected"]
        if (index not in (0,1,2) or observed["tapped"]!=(index!=2)
                or observed["viewer"]!=observed["read"]
                or (observed["read"] and (index==2 or not r["receipts"][index]))):
            raise ValueError("inconsistent viewer receipt")
        for key in ("tapped","read","viewer"):
            actual[key] += int(observed[key])
        if not observed["viewer"]:
            actual["misses"].append(i)
        selection.append(2*i+commit["prefer"])
        request.append(decision["requested"])
        values.append(decision["value"])
        live.append(proposal)
        delays.append(decision["ended"]-(origin+r["early"][1]))
    actual.update(n=len(rows),requested=sum(request),prefer_right=sum(i%2 for i in selection),
                  seconds_to_request=[min(delays),sorted(delays)[len(delays)//2],max(delays)])
    return actual,torch.tensor(selection),torch.tensor(request),torch.tensor(values),live


@torch.no_grad()
def replay(net,data,trace,executed):
    actual,ids,requests,values,outputs = trace
    now,then,gain,_ = second_data.forecast(net,data)
    mask = gain>second.PRICE
    final = select(second.votes(now,then,mask.repeat_interleave(2)),ids)
    if executed:
        torch.testing.assert_close(gain,values,atol=5.e-5,rtol=5.e-5)
        if not torch.equal(requests,mask):
            raise ValueError("independent replay disagrees on requesting more input")
        for key,x in (("forecast",final.forecast.sigmoid()),("p",final.action.softmax(1))):
            torch.testing.assert_close(x,torch.tensor([p[key] for p in outputs]),atol=5.e-5,rtol=5.e-5)
        for key,x in (("answer",final.word),("selected",final.action)):
            if x.argmax(1).tolist()!=[p[key] for p in outputs]:
                raise ValueError("different action on replay")
    labels = select(data.desk.truth,ids)
    ok = matches(final,labels)
    pick = final.action.argmax(1)
    possible = (pick<2)&labels.forecast[torch.arange(len(pick)),pick.clamp(max=1)].bool()
    failures = (~possible).nonzero().flatten().tolist()
    if executed and not set(failures).issubset(actual["misses"]):
        raise ValueError("reported success on nonexistent selection")
    return dict(executed=executed,requested=int(mask.sum()),fields=ok.sum(0).tolist(),
                joint_failures=(~ok[:,-1]).nonzero().flatten().tolist(),
                possible_reads=int(possible.sum()),selection_misses=failures,
                failed_execution=sorted(set(actual["misses"])-set(failures)) if executed else None)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    start = time.perf_counter()
    data = second_data.load(args.recordings,args.split)
    if data.desk.info["count"]!=72 or data.desk.info["clusters"]!=6:
        raise ValueError("incomplete recording")
    results = []
    trace = protocol(args.recordings,file_id(args.folder/"look-16033.safetensors"))
    for j,seed in enumerate((16033,16039)):
        base = args.prior/f"all-{seed}.safetensors"
        current = args.folder/f"look-{seed}.safetensors"
        model,meta = second.read(current)
        if (meta["recipe"]["seed"]!=seed or meta["recipe"]["base"]!=file_id(base)
                or meta["recipe"]["data"]!=file_id(second_data.__file__)
                or [s["tag"] for s in meta["recipe"]["fit"]]!=["icons-fit","details-fit"]):
            raise ValueError("different course or base")
        original,_ = sight.read(base)
        results.append(dict(seed=seed,model=file_id(current),actual=replay(model,data,trace,j==0),
                            replay=second_data.compare(model,data,original)))
    return dict(execution=trace[0],records=data.desk.info,timing=data.timing,
                results=results,fields=["class","both forecasts","chosen location","joint"],
                scope="First seed controls the location. Preference pairs, shadow seed and controls replay the same recordings.",
                price=second.PRICE,source=file_id(__file__),data=file_id(second_data.__file__),
                elapsed=time.perf_counter()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("recordings","folder","prior"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--split",choices=("icons-test","details-test"),required=True)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
