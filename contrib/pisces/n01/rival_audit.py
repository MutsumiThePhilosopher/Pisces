"""Post-hoc error localization. Only the examiner has the source positions.

Measure how performance would change if (a) the highest-weight row were
read in isolation, (b) the examiner revealed the correct row. Neither
intervention is part of deployment. No training labels leave this process.
"""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .backbone import file_id
from .resident import Resident
from .rival_exam import release
from .rival_turn import restore


def decision(decoder,values):
    z = decoder.values(values)
    predicted = decoder.predict(z)
    action = decoder.policy(torch.cat((z,predicted.sigmoid()),-1)).argmax(-1)
    return decoder.word(z).argmax(-1),predicted>0,action


def joint(x,truth):
    hit,forecast,action = x
    return ((hit==truth) & (action==truth) &
            (forecast==(truth[:,:,None]==torch.arange(7))).all(-1))


@torch.inference_mode()
def localize(agent,inputs,report,root):
    plan = report["plan"]
    samples,order,material = release(plan["seed"],plan["count"],plan["extra"])
    from hashlib import sha256
    if any(sha256(v).hexdigest()!=plan["files"][k] for k,v in material.items()):
        raise ValueError("different data")
    truth = torch.tensor([item.targets for item in samples])
    source = torch.tensor([item.positions for item in samples])
    changed = torch.tensor([item.changed for item in samples])
    axes = torch.arange(6)[None]
    key = axes==changed[:,None]
    masks = dict(confirmed=key&(truth!=7),open=key&(truth==7),initial=(axes%3==0).expand_as(key),
                 latest_unchanged=(axes%3==1)&~key,view=(axes%3==2).expand_as(key))
    arms = {}
    for label,details in report["manifests"].items():
        reader = details["reader"]
        writer = details["writer"]
        location = root/("write-"+(writer["surface"] or "base")+".safetensors")
        path = root/(label+".safetensors")
        if (file_id(location)!=reader["memory"] or file_id(path)!=reader["output"] or
                reader["inputs"]!=inputs):
            raise ValueError("unmatched run")
        cache = restore(location,agent.decoder.c,len(samples))[order]
        _,values = agent.decoder.unpack(cache[:,:,:-2])
        rows = torch.arange(len(samples))[:,None]
        gold = joint(decision(agent.decoder,values[rows,source]),truth)
        responses = load_file(path)
        for mode in ("base","new","rekey","latest"):
            prefix = mode+"."
            if prefix+"vote" not in responses:
                continue
            x = {k[len(prefix):]:v[order] for k,v in responses.items() if k.startswith(prefix)}
            trained = joint((x["vote"].argmax(-1),x["pages"]>.5,x["action"]),truth)
            pos = x["origin"]
            top = joint(decision(agent.decoder,values[rows,pos]),truth)
            right = pos==source
            cases = dict(took_correct=right,joint=trained,hard=top,provided_source=gold,
                         recoverable_by_source=~trained&gold,wrong_after_cue=~trained&right,
                         mixing_hurt=~trained&top,mixing_helped=trained&~top,
                         same_result_wrong_source=trained&~right)
            arms[label+"."+mode] = {k:dict(n=int(mask.sum()),
                                       **{t:int((mask&v).sum()) for t,v in cases.items()})
                                     for k,mask in masks.items()}
    return arms


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path,nargs=4)
    cli.add_argument("folders",nargs="+",type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    model = Resident(*args.model)
    hashes = [file_id(p) for p in args.model]
    output = {}
    for folder in args.folders:
        report = folder.with_suffix(".json")
        output[folder.name] = dict(report=file_id(report),
            breakdown=localize(model,hashes,json.loads(report.read_bytes()),folder))
    print(json.dumps(dict(program=file_id(__file__),inputs=hashes,studies=output),indent=2))
