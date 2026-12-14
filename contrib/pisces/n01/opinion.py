"""Independent next-token forecasts on fabricated, inert relative name pairs.

This role never touches the search application, sees historical replies
or runs any of the strings. Only two logits and a top-token category leave.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from time import monotonic

import torch

from .backbone import choice_ids,file_id,load,prompt,reset,resources


METHODS = (
    "fnmatch.fnmatchcase(path, pattern)",
    "Path(root).glob(pattern)",
    "glob.glob(pattern, root_dir=root, recursive=True)",
    "PureWindowsPath(path).match(pattern)",
    "Path(root).glob(pattern, case_sensitive=False)",
    "PurePosixPath(path).match(pattern)",
)


def request(method,target,expression):
    if type(method) is not int or not 0<=method<len(METHODS):
        raise ValueError("unknown public operation")
    for value,pattern in ((target,r"[a-zA-Z0-9_.-]+"),(expression,r"[a-zA-Z0-9_.?*-]+")):
        if (type(value) is not str or not 1<=len(value)<=96 or len(value.split("/"))>4
                or any(s in (".","..") or not re.fullmatch(pattern,s) for s in value.split("/"))):
            raise ValueError("expected synthetic relative text")
    return ("Python 3.12 on Linux. The directory root contains just one regular file at the relative path "
            f"'{target}' and its parent directories. Set path='{target}', pattern='{expression}'. "
            f"Consider {METHODS[method]}. Does the file match or appear in the result? "
            "Return only 1 for yes or 0 for no.")


def expand(rows):
    if type(rows) is not list or not 1<=len(rows)<=32:
        raise ValueError("bounded comparison")
    text = []
    for record in rows:
        if type(record) is not list or len(record)!=2:
            raise ValueError("required pair and candidates")
        pair,options = record
        if (not isinstance(pair,list) or len(pair)!=2 or pair[0]==pair[1] or
                not isinstance(options,list) or not 1<=len(options)<=12):
            raise ValueError("no valid comparisons")
        for item in options:
            if type(item) is not list or len(item)!=2:
                raise ValueError("one file and one pattern")
            text.extend(request(mode,*item) for mode in pair)
    return text


@torch.inference_mode()
def ask(processor,model,rows,batch,device,report=False):
    if not 1<=batch<=24:
        raise ValueError("unsupported batch")
    texts = expand(rows)
    ids = choice_ids(processor.tokenizer,("0","1"))
    buckets = defaultdict(list)
    for i,text in enumerate(texts):
        words = prompt(processor,text).input_ids
        if not 24<words.size(1)<256 or words.size(0)!=1:
            raise ValueError("bad request length")
        buckets[words.size(1)].append((i,words))
    start = monotonic()
    pairs = [None]*len(texts)
    calls = 0
    for width,group in sorted(buckets.items()):
        for j in range(0,len(group),batch):
            selected = group[j:j+batch]
            inputs = torch.cat([w for _,w in selected],0).to(device)
            reset(model)
            out = model(input_ids=inputs,use_cache=False,logits_to_keep=1)
            if out.past_key_values is not None:
                raise RuntimeError("unexpected state")
            logits = out.logits[:,-1].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("nonfinite semantic forecast")
            choice = logits[:,ids].softmax(-1)[:,1].tolist()
            top = logits.argmax(1).tolist()
            for (k,_),p,index in zip(selected,choice,top,strict=True):
                pairs[k] = [p,ids.index(index) if index in ids else -1]
            calls += 1
            reset(model)
        if report:
            print(width,len(group),calls,round(monotonic()-start,2),file=sys.stderr,flush=True)
    return dict(answers=pairs,calls=calls,computed_tokens=sum(k*len(v) for k,v in buckets.items()),
                count=len(texts),outside=sum(x[1]==-1 for x in pairs),seconds=monotonic()-start)


def run(args):
    start = monotonic()
    samples = json.loads(args.questions.read_bytes())
    expand(samples)
    processor,model,spec = load(args.model,device=args.device,threads=args.threads)
    if args.device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    result = ask(processor,model,samples,args.batch,args.device,report=True)
    peak = torch.cuda.max_memory_allocated() if args.device=="cuda" else None
    return dict(stage="opinions",program=file_id(__file__),questions=file_id(args.questions),
                model=spec["model"],revision=spec["revision"],batch=args.batch,device=args.device,
                peak=peak,elapsed=monotonic()-start,resources=resources(),**result)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("questions",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--batch",type=int,default=8)
    print(json.dumps(run(parser.parse_args()),allow_nan=False))
