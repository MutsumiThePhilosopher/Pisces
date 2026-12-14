"""Frozen native language controls for two short, complete histories.

Only the three displayed messages enter. Location and the preferred action
are separate calls, using the same messages with different questions.
No forced answer is passed from one call to the next.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch

from .backbone import choice_ids,file_id,load,reset,resources
from .bridge import Passage
from .file_scene import CHOICES,LETTERS
from .listen import choice_scores


ACTION = "你会先做哪一个动作？只回答一个字母。A 从左边打开，B 从右边打开，C 两边都没有就暂不打开。"


def visible(rows,mode):
    if mode not in ("question","receipt","full"):
        raise ValueError("unknown information condition")
    parts,bytes_used = [],[]
    for row in rows:
        if (type(row)!=list or len(row)!=3 or any(type(t)!=str or not t for t in row)):
            raise ValueError("expected three visible strings")
        shown = row[{"question":2,"receipt":1,"full":0}[mode]:]
        parts.append("\n".join(shown)+"\n")
        bytes_used.append(len("\n".join(shown[:-1]).encode()))
    return parts,bytes_used


@torch.inference_mode()
def predict(pipe,model,texts,targets,batch,name):
    groups = defaultdict(list)
    index = defaultdict(list)
    for i,s in enumerate(texts):
        index[pipe.prefix+s+pipe.suffix].append(i)
    for t in index:
        groups[len(pipe.tokens([t])[0])].append(t)
    fields = {}
    tokens = used = calls = 0
    started = time.monotonic()
    for length,items in sorted(groups.items()):
        for start in range(0,len(items),batch):
            current = items[start:start+batch]
            reset(model)
            seq = pipe.tokens(current)
            out = pipe.language(input_ids=seq,past_key_values=None,use_cache=False,return_dict=True)
            if out.past_key_values is not None:
                raise ValueError("cache retained across language questions")
            score = choice_scores(pipe.head(out.last_hidden_state[:,-1]).float(),targets)
            for key,x in score.items():
                if not x.isfinite().all():
                    raise ValueError("invalid language scores")
                if key not in fields:
                    fields[key] = x.new_empty((len(texts),*x.shape[1:]))
                for row,t in enumerate(current):
                    fields[key][index[t]] = x[row]
            tokens += sum(length*len(index[t]) for t in current)
            used += seq.numel()
            calls += 1
            del out
        print(name,length,len(items),calls,round(time.monotonic()-started,2),file=sys.stderr,flush=True)
    return fields,dict(seconds=time.monotonic()-started,calls=calls,requests=len(texts),
                       distinct=len(index),total_tokens=tokens,executed_tokens=used)


def run(args):
    if (args.output.exists() or args.batch<1 or not args.modes or len(set(args.modes))!=len(args.modes)):
        raise ValueError("use new weights path and valid settings")
    rows = json.loads(args.prompts.read_bytes())
    if not rows:
        raise ValueError("empty input")
    processor,model,info = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    report,answers = {},{}
    for mode in args.modes:
        questions,lengths = visible(rows,mode)
        for key,prompt,letters in (("belief",CHOICES,LETTERS),("action",ACTION,LETTERS[:3])):
            name = mode+"."+key
            inputs = [q+prompt for q in questions]
            ids = torch.tensor(choice_ids(pipe.tokenizer,letters))
            fields,timing = predict(pipe,model,inputs,ids,args.batch,name)
            answers.update({name+"."+k:v for k,v in fields.items()})
            report[name] = dict(**timing,ids=ids.tolist(),max_history_bytes=max(lengths))
    save_file(answers,str(args.output))
    return dict(program=file_id(__file__),rows=file_id(args.prompts),base=info,measurements=report,
                votes=file_id(args.output),resources=resources(),batch=args.batch,
                limits="Two independent first-token predictions. The read probabilities are marginal, not a third learned head.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("prompts",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--modes",nargs="+",default=["question","full"])
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
