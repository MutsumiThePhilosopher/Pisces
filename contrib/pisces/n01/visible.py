"""Compare bounded neural memory with unmodified Qwen given zero or explicit text."""
import argparse
from pathlib import Path
import json
import time

import torch

from .backbone import choice_ids, file_id, load, reset, resources
from .bridge import Passage
from .closed import write_inputs
from .curriculum import CUES
from .schedule import ASK, DAYS


def alternatives(group):
    return {"visible":group,
            "summary":[f"原定{a}，最终{b}。" for a in DAYS for b in DAYS],
            "none":[""]*4}


def compute(pipe,text,tokens):
    ids = pipe.tokens(text)
    output = pipe.language(input_ids=ids,use_cache=False,return_dict=True)
    if output.past_key_values is not None:
        raise RuntimeError("cache enabled")
    logits = pipe.head(output.last_hidden_state[:,-1]).float()
    return logits.argmax(1).tolist(),logits[:,tokens].argmax(1).tolist(),ids.size(1)


@torch.inference_mode()
def audit(path,split,threads,treatment="listed"):
    proc,model,meta = load(path,threads=threads)
    pipe = Passage(model,proc.tokenizer)
    tokens = choice_ids(proc.tokenizer,DAYS)
    results = {}
    first = time.perf_counter()
    for tag in ("visible","summary","none"):
        for latest in (0,1):
            records = []
            memo = {}
            for group in write_inputs(split):
                memories = alternatives(group)[tag]
                count = max(len(x.encode("utf-8")) for x in memories)
                if count>4096:
                    raise ValueError("explicit budget exceeded")
                cue = ASK[split][0][latest]+CUES[treatment]
                text = [(pipe.prefix+(item+"\n" if item else "")+cue+pipe.suffix) for item in memories]
                reset(model)
                if tuple(text) not in memo:
                    memo[tuple(text)] = compute(pipe,text,tokens)
                raw,restricted,length = memo[tuple(text)]
                truth = [(i%2 if latest else i//2) for i in range(4)]
                def pairs(hit):
                    return sum(int(hit[i] and hit[i^(1 if latest else 2)])
                               for i in ((0,2) if latest else (0,1)))
                a = [raw[j]==tokens[t] for j,t in enumerate(truth)]
                b = [restricted[j]==t for j,t in enumerate(truth)]
                records.append(dict(next_ids=raw,restricted=restricted,raw=sum(a),forced=sum(b),raw_pairs=pairs(a),
                                    forced_pairs=pairs(b),memory_bytes=count,total_tokens=length))
            summary = {k:sum(r[k] for r in records) for k in ("raw","forced","raw_pairs","forced_pairs")}
            results[tag+("_current" if latest else "_initial")] = dict(total=len(records)*4,
                         distinct_batches=len(memo),summary=summary,rows=records)
    changed = {kind:score_versions(results[kind+"_initial"]["rows"],results[kind+"_current"]["rows"],tokens)
               for kind in ("visible","summary","none")}
    return dict(versions=meta,split=split,results=results,resources=resources(),seconds=time.perf_counter()-first,
                cue=treatment,temporal=changed,
                source=file_id(Path(__file__)),raw_ids=tokens,
                note="Summary is privileged, written from true dates. Repeated alternatives reused, not independent. "
                     "Each record fits in 4096 bytes. No state, tool action or model updates.")


def score_versions(first,last,tokens):
    results = {}
    for key,indices in (("changed",(1,2)),("confirmed",(0,3))):
        counts = [0,0]
        for before,now in zip(first,last,strict=True):
            for idx in indices:
                a,b = divmod(idx,2)
                counts[0] += int((before["next_ids"][idx],now["next_ids"][idx])==(tokens[a],tokens[b]))
                counts[1] += int((before["restricted"][idx],now["restricted"][idx])==(a,b))
        results[key] = dict(n=len(first)*2,raw=counts[0],forced=counts[1])
    return results


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("--split",choices=("dev","test"),default="dev")
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--cue",choices=tuple(CUES),default="listed")
    o = cli.parse_args()
    print(json.dumps(audit(o.model,o.split,o.threads,o.cue),indent=2,allow_nan=False))
