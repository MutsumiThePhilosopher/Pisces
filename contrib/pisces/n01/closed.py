"""Three-process held-out evaluation. No past text crosses the handoff.

1. encode: write only a fixed-size tensor. No later prompts or targets.
2. ask: read tensor, supply fixed later questions. No notices or answer key.
3. score: open the selected page in the isolated calendar and check the key.
"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .backbone import choice_ids,file_id,load,reset,resources
from .bridge import Bridge,Layout,Passage
from .schedule import ASK, DAYS, FORMS, IDENTITIES, SUFFIX


def permutation(count):
    order = list(range(count))
    random.Random(41723+count).shuffle(order)
    return order


def write_inputs(split):
    for i,name in enumerate(IDENTITIES[split]):
        fmt = FORMS[split][i%len(FORMS[split])]
        yield [fmt.format(name=name,old=a,new=b) for a in DAYS for b in DAYS]


def mount(path,adapter,threads):
    with safe_open(adapter,framework="pt") as f:
        meta = f.metadata()
    processor,m,record = load(path,threads=threads)
    if meta["model"]!=record["revision"]:
        raise ValueError("wrong model revision")
    reset(m)
    pipe = Passage(m,processor.tokenizer)
    c = Layout(**json.loads(meta["layout"]))
    # Parallel FP32 reductions of the same embedding table differ by an ULP.
    # Keep the exact checkpoint scale for the actual network on every thread count.
    if c.hidden!=record["width"] or not math.isclose(c.scale,pipe.scale,rel_tol=1e-6):
        raise ValueError("wrong embedding size or type")
    bridge = Bridge(c)
    bridge.load_state_dict(load_file(str(adapter)),strict=True)
    bridge.eval().requires_grad_(False)
    return pipe,bridge,dict(base=record,step=int(meta["step"]),adapter=file_id(adapter))


@torch.inference_mode()
def encode(args):
    pipe,bridge,meta = mount(args.model,args.adapter,args.threads)
    start = time.perf_counter()
    carry = []
    rejected = []
    for batch in write_inputs(args.split):
        initial = bridge.initial(len(batch))
        carry.append(pipe.write(bridge,initial,batch).submitted.clone())
        rejected.append(pipe.write(bridge,initial,batch,write=False).submitted.clone())
    states = torch.cat(carry)
    off = torch.cat(rejected)
    if off.any() or not torch.isfinite(states).all():
        raise RuntimeError("disabled write or finite-state audit failed")
    data = {"state":states[permutation(len(states))].contiguous()}
    destination = Path(args.path)
    if destination.exists():
        raise FileExistsError("preserve previous snapshots")
    save_file(data,str(destination))
    return dict(versions=meta,shape=list(states.shape),split=args.split,sha256=file_id(destination),
                size=destination.stat().st_size,bytes_per_history=bridge.c.state_bytes,
                all_disabled_writes_equal_zero=True,seconds=round(time.perf_counter()-start,3),
                resources=resources(),program=file_id(__file__))


def response(pipe,bridge,s,question,options,tokens,read):
    # These inputs are shared by all histories, independent of their identities.
    step = pipe.question(bridge,s,[question]*len(s),stem="",read=read)
    out = pipe.choices(bridge,step,[options]*len(s))
    selected = out.logits[:,tokens]
    if not all(torch.isfinite(t).all() for t in out):
        raise ValueError("nonfinite responses")
    return [dict(raw=int(a),binary=int(b),answer_prob=p,forecast=f,choice=int(c))
            for a,b,p,f,c in zip(out.logits.argmax(-1).tolist(),selected.argmax(-1).tolist(),
                                 selected.softmax(-1).tolist(),out.prediction.sigmoid().tolist(),
                                 out.policy.argmax(-1).tolist())]


def read_only_state(filename,bridge):
    with safe_open(filename,framework="pt") as f:
        if list(f.keys())!=["state"] or f.metadata():
            raise ValueError("unexpected side-channel data")
        data = f.get_tensor("state")
    if data.shape[1:]!=(bridge.c.slots,bridge.c.width) or data.dtype!=torch.float32:
        raise ValueError("wrong carry shape or precision")
    if not torch.isfinite(data).all() or len(data)%4:
        raise ValueError("invalid carry")
    return data


@torch.inference_mode()
def ask(args):
    from .curriculum import CUES
    pipe,bridge,meta = mount(args.model,args.adapter,args.threads)
    data = read_only_state(args.path,bridge)
    tokens = choice_ids(pipe.tokenizer,DAYS)
    t0 = time.perf_counter()
    # Recover the fixed experiment design only for deterministic interventions.
    order = permutation(len(data))
    inverse = np.argsort(order)
    out = {}
    for latest in (0,1):
        cue = ASK[args.split][0][latest]+CUES[args.cue]
        options = DAYS if latest else DAYS[::-1]
        cases = {}
        shifted = [int(inverse[i^(1 if latest else 2)]) for i in order]
        for key,buffer,read in (("ordinary",data,True),("swap",data[shifted],True),
                                ("cut_read",data,False),("clear",torch.zeros_like(data),True)):
            guesses = []
            for s in buffer.split(4):
                guesses.extend(response(pipe,bridge,s,cue,options,tokens,read))
            cases[key] = guesses
        out[latest] = dict(options=list(options),runs=cases)
    return dict(versions=meta,memory=file_id(args.path),split=args.split,outputs=out,language_tokens=tokens,cue=args.cue,
                seconds=round(time.perf_counter()-t0,3),resources=resources(),program=file_id(__file__))


def grade_rows(rows,options,tokens,latest):
    from .schedule import Episode
    flags = []
    errors = []
    details = []
    for j,r in enumerate(rows):
        episode = Episode("","",tuple(options),(j//2)%2,j%2,latest)
        counterfactual = [episode.open(a)["returned"] for a in (0,1)]
        selected = episode.open(r["choice"])
        actual = np.array(counterfactual)
        prob = np.array(r["forecast"])
        errors.append(float(np.mean((actual-prob)**2)))
        raw = r["raw"]==tokens[episode.truth]
        binary = r["binary"]==episode.truth
        precise = bool(np.all((prob>.5)==actual))
        acted = selected["returned"]
        flags.append([raw,binary,precise,acted,raw and precise and acted,binary and precise and acted])
        details.append([int(r["raw"]),int(r["binary"]),int(r["choice"]),int(prob[0]>.5),int(prob[1]>.5)])
    flags = np.array(flags,dtype=bool)
    keys = ("raw","forced","both_outcomes","open_success","joint","forced_joint")
    pairs = flags.reshape(-1,2,2,len(keys)).all(axis=2 if latest else 1)
    return dict(n=len(rows),pairs=len(rows)//2,individual={k:int(v) for k,v in zip(keys,flags.sum(0))},
                paired={k:int(v) for k,v in zip(keys,pairs.sum((0,1)))},
                paired_joint_by_background=pairs[:,:,4].sum(1).tolist(),brier=float(np.mean(errors)),
                choices=details)


def score(ledger,closed):
    if (ledger["sha256"]!=closed["memory"] or ledger["split"]!=closed["split"] or
            ledger["versions"]["adapter"]!=closed["versions"]["adapter"] or
            ledger["shape"][0]!=len(IDENTITIES[ledger["split"]])*4 or
            ledger["program"]!=closed["program"]):
        raise ValueError("unmatched experiment")
    cases = {}
    for label,task in closed["outputs"].items():
        latest = int(label)
        summary = {}
        n = ledger["shape"][0]
        inverse = np.argsort(permutation(n))
        for arm,pred in task["runs"].items():
            if len(pred)!=n:
                raise ValueError("incomplete predictions")
            rows = [pred[i] for i in inverse]
            summary[arm] = grade_rows(rows,task["options"],closed["language_tokens"],latest)
        # With no state, the only deterministic input across rows is identical.
        if len({tuple(x) for x in summary["clear"]["choices"]})!=1:
            raise RuntimeError("row identity leakage in cleared control")
        if not ledger["all_disabled_writes_equal_zero"]:
            raise RuntimeError("disabled write was not equivalent to zero state")
        actual = summary["ordinary"]["choices"]
        expected = [actual[i^(1 if latest else 2)] for i in range(n)]
        swapped = summary["swap"]["choices"]
        transfers = sum(a==b for a,b in zip(expected,swapped))
        changed = sum(a!=b for a,b in zip(actual,swapped))
        changed_all = sum(x[0]!=y[0] and x[2]!=y[2] and x[3:]!=y[3:] and y==z
                          for x,y,z in zip(actual,swapped,expected))
        for r in summary.values():
            r.pop("choices")
        cases["current" if latest else "initial"] = dict(scores=summary,swap_transferred=transfers,
            swap_changed=changed,swap_changed_all_three_and_transferred=changed_all,
            disabled_write="verified zero at source. Reuses clear, not counted twice")
    return dict(split=ledger["split"],versions=ledger["versions"],categories=cases,cue=closed.get("cue","listed"),
                bytes_per_history=ledger["bytes_per_history"],total_bytes=ledger["size"],
                read_seconds=closed["seconds"],write_and_check_seconds=ledger["seconds"],
                resources=[ledger["resources"],closed["resources"]],program=ledger["program"])


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="sub",required=True)
    for name in ("encode","ask"):
        p = commands.add_parser(name)
        p.add_argument("model")
        p.add_argument("adapter")
        p.add_argument("path")
        p.add_argument("--split",choices=("dev","test"),default="dev")
        p.add_argument("--threads",type=int,default=3)
        if name=="ask":
            p.add_argument("--cue",choices=("listed","reversed","unlisted"),default="listed")
    s = commands.add_parser("score")
    s.add_argument("ledger",type=Path)
    s.add_argument("answers",type=Path)
    args = cli.parse_args()
    if args.sub=="score":
        result = score(json.loads(args.ledger.read_text()),json.loads(args.answers.read_text()))
    else:
        result = (encode if args.sub=="encode" else ask)(args)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
