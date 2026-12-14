"""Frozen text baselines for the one changed question per background branch.

Each row is independent. Use only the visible episode and a later question.
The top-three retrieval computes character similarity in this episode, with
no label-derived summaries, date parser or held-out dictionary. No cross-
row attention or generation cache. These controls measure speech only.
"""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch

from .backbone import choice_ids,file_id,load,reset,resources
from .bridge import Passage
from .encounters import WORDS
from .listen import choice_scores


def grams(text):
    return Counter(text[i:i+n] for n in (1,2,3) for i in range(len(text)+1-n)
                   if all(ch.isalnum() for ch in text[i:i+n]))


def retrieve(visible,prompt,k):
    query = grams(prompt)
    documents = [grams(s) for s in visible]
    df = Counter(g for item in documents for g in item)
    def weight(s):
        return {g:v*(math.log((1+len(visible))/(df[g]+1))+1) for g,v in s.items()}
    def similarity(q,x):
        scale = math.sqrt(sum(v*v for v in q.values())*sum(v*v for v in x.values()))
        return sum(v*x.get(g,0.) for g,v in q.items())/scale if scale else 0.
    q = weight(query)
    score = [similarity(q,weight(x)) for x in documents]
    order = sorted(range(len(score)),key=lambda j:(score[j],j),reverse=True)[:k]
    return sorted(order)


def context(messages,question,mode):
    if mode=="none":
        return "",[],0
    if not 0<len(messages)<=8 or any(len(row)!=2 for row in messages):
        raise ValueError("bad history")
    visible = [row[0] for row in messages]
    stored = json.dumps(messages,ensure_ascii=False,separators=(",",":")).encode("utf-8")
    if len(stored)>16448:
        raise ValueError("exceeded explicit memory limit")
    if mode=="recent":
        keep = list(range(max(0,len(visible)-3),len(visible)))
    elif mode=="retrieved":
        keep = retrieve(visible,question,3)
    elif mode=="full":
        keep = list(range(len(visible)))
    else:
        raise ValueError("unknown text baseline")
    return "\n".join(visible[j] for j in keep)+"\n",keep,len(stored)


@torch.inference_mode()
def predict(pipe,model,rows,mode,batch,targets):
    start = time.perf_counter()
    prompts = defaultdict(list)
    sizes,retained = [],[]
    for j,(messages,question) in enumerate(rows):
        history,indices,stored = context(messages,question,mode)
        sizes.append(stored)
        retained.append(sum(1<<i for i in indices))
        text = pipe.prefix+history+question+"请只写星期几，无法确定就写未知。"+pipe.suffix
        prompts[text].append(j)
    groups = defaultdict(list)
    for text in prompts:
        groups[pipe.tokens([text]).size(1)].append(text)
    out = {"mask":torch.tensor(retained)}
    calls,work,original = 0,0,0
    for length,group in sorted(groups.items()):
        for offset in range(0,len(group),batch):
            texts = group[offset:offset+batch]
            reset(model)
            seq = pipe.tokens(texts)
            h = pipe.language(input_ids=seq,past_key_values=None,use_cache=False,return_dict=True)
            if h.past_key_values is not None:
                raise RuntimeError("unexpected cache")
            fields = choice_scores(pipe.head(h.last_hidden_state[:,-1]).float(),targets)
            calls += 1
            work += seq.numel()
            for i,t in enumerate(texts):
                original += len(prompts[t])*length
                for name,x in fields.items():
                    if name not in out:
                        out[name] = x.new_empty(len(rows),*x.shape[1:])
                    out[name][prompts[t]] = x[i]
        print(mode,length,len(group),calls,round(time.perf_counter()-start,2),file=sys.stderr,flush=True)
    return out,dict(calls=calls,distinct=len(prompts),expended_tokens=work,total_tokens=original,
                    mean_tokens=original/len(rows),retained_max=max(sizes),seconds=time.perf_counter()-start)


def run(args):
    if args.output.exists():
        raise FileExistsError("preserve results")
    if args.batch<=0 or len(set(args.modes))!=len(args.modes):
        raise ValueError("bad settings")
    items = json.loads(args.rows.read_text())
    if not items or any(len(row)!=2 or not isinstance(row[1],str) for row in items):
        raise ValueError("missing prompt")
    processor,model,b = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    ids = torch.tensor(choice_ids(pipe.tokenizer,WORDS))
    report,out = {},{}
    for mode in args.modes:
        data,timing = predict(pipe,model,items,mode,args.batch,ids)
        out.update({mode+"."+name:x for name,x in data.items()})
        report[mode] = timing
    save_file(out,str(args.output))
    return dict(program=file_id(__file__),rows=file_id(args.rows),responses=file_id(args.output),
                base=b,resources=resources(),modes=report,n=len(items),tokens=ids.tolist(),batch=args.batch,
                note="Frozen LM only. Chronology retained. Seconds stored but not printed to LM. "
                     "Repeated identical prompts evaluated once within each mode. Index rebuilt from stored bytes.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("rows",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--batch",type=int,default=6)
    cli.add_argument("--modes",nargs="+",default=["none","retrieved","full"],
                     choices=("none","recent","retrieved","full"))
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
