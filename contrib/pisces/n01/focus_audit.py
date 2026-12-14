"""Locate transfer failures. Never fit or alter anything from these held samples."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np

from .address import question,read_model
from .backbone import file_id
from .closed import mount,permutation,read_only_state
from .query_probe import grade
from .schedule import ASK


@torch.no_grad()
def run(args):
    pipe,bridge,meta = mount(args.model,args.adapter,args.threads)
    reader,description = read_model(args.reader,meta)
    base = {}
    for location in args.memory:
        ledger = json.loads(Path(str(location)+"-encoder.json").read_text())
        file = str(location)+".safetensors"
        if ledger["versions"]["adapter"]!=meta["adapter"] or file_id(file)!=ledger["sha256"]:
            raise ValueError("bad handoff")
        split = ledger["split"]
        s = read_only_state(file,bridge)
        ordered = s[np.argsort(permutation(len(s)))]
        values = reader.memory(ordered.flatten(1)-reader.mem_center).numpy()
        masks = [np.arange(len(s))%4==i for i in range(4)]
        # Hold the question modulator on the role it was trained for. This
        # gold intervention is a diagnostic upper comparator only.
        section = dict(role_given=grade(values),count=len(s),
                       means_for_00_01_10_11=[values[m].mean(0).tolist() for m in masks],
                       min_margin_of_confirmations=float(np.abs(values[masks[0]|masks[3]]).min()))
        for which in ("fit","dev","test"):
            qs = torch.cat([question(pipe,q) for q in ASK[which][0]])
            gates = reader.question(qs-reader.question_center).numpy()
            projected = values@gates.T
            section[which] = dict(weights=gates.tolist(),latent=grade(projected),
                                  mean_changed_abs_signal=float(np.abs(projected[masks[1]|masks[2]]).mean()))
        base[split] = section
    return dict(summary=base,reader=file_id(args.reader),descriptor=description,script=file_id(__file__),
                note="No updates. Latent signs and oracle routing are diagnostics, not behavioral scores.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("adapter")
    cli.add_argument("reader")
    cli.add_argument("memory",nargs="+")
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
