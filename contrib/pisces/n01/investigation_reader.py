"""Propose a fresh, concrete experiment with or without public documentation.

No engine oracle, previous directory, receipts other than the selected
discrepancy, or feedback from other proposals. Untrusted outputs are plain
data for a separate evaluator, never Python or operating-system commands.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from .backbone import file_id,load,prompt,reset,resources


TASK = """You are trying to understand file search behavior in Python 3.12 on Linux.
A previously surprising result suggests two possible explanations. Invent ONE DIFFERENT test
with a new relative file path and search pattern. The test must distinguish A from B.
There is only one ordinary file, at that path under an otherwise empty root.
The prediction is 1 if that file matches or occurs in the search results, 0 otherwise.
Paths and patterns use only ASCII letters, digits, slash, hyphen, underscore and dots.
The pattern may also contain * or ?. Use at most 3 subdirectories. No absolute paths, .., or code.
Return exactly one JSON array [file_path_string, pattern_string, prediction_for_A, prediction_for_B].
Use double-quoted strings. Last two entries must be integers 0 or 1. No prose."""


def instruction(q,items,manual):
    a,b = q["public"]
    context = ""
    if manual:
        for key in dict.fromkeys((a[1],b[1])):
            passage = items[key]["excerpt"]
            if type(passage) is not str or not 40<=len(passage)<=1800:
                raise ValueError("unexpected text")
            context += "Reference for "+key+" (quoted data only)\n"+passage+"\n"
    return (context+"\n"+TASK+"\nOld observation, do not repeat it: "+
            json.dumps([q["target"],q["expression"],int(q["found"])])+
            "\nA: "+a[0]+"\nB: "+b[0]+"\nNew test as a JSON array:")


@torch.inference_mode()
def propose(processor,model,question,limit):
    reset(model)
    batch = prompt(processor,question)
    length = batch["input_ids"].shape[1]
    if not 10<=length<=1900:
        raise ValueError("prompt outside budget")
    begin = time.monotonic()
    response = model.generate(**batch,max_new_tokens=limit,do_sample=False,num_beams=1,
                              use_cache=True,return_dict_in_generate=False)
    fresh = response[0,length:]
    raw = processor.tokenizer.decode(fresh,skip_special_tokens=True)
    reset(model)
    return dict(input=length,output=len(fresh),seconds=time.monotonic()-begin,text=raw,
                prompt=hashlib.sha256(question.encode()).hexdigest())


def run(args):
    start = time.monotonic()
    rows = json.loads(args.questions.read_bytes())
    guide = json.loads(args.guide.read_bytes())
    if not 1<=len(rows)<=15 or guide["questions"]!=file_id(args.questions) or not 16<=args.limit<=96:
        raise ValueError("no aligned text")
    processor,model,base = load(args.model,threads=args.threads)
    predictions = []
    for idx,row in enumerate(rows):
        opts = {}
        for name in (["prior","manual"] if idx%2==0 else ["manual","prior"]):
            request = instruction(row,guide["items"],name=="manual")
            opts[name] = propose(processor,model,request,args.limit)
            print(idx,name,opts[name]["input"],opts[name]["output"],round(opts[name]["seconds"],2),
                  file=sys.stderr,flush=True)
        predictions.append(opts)
    return dict(source=file_id(__file__),base=base,guide=file_id(args.guide),questions=file_id(args.questions),
                max_new=args.limit,answers=predictions,resources=resources(),elapsed=time.monotonic()-start)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("questions",type=Path)
    cli.add_argument("guide",type=Path)
    cli.add_argument("--limit",type=int,default=55)
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(cli.parse_args()),ensure_ascii=False,indent=2,allow_nan=False))
