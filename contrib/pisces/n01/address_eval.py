"""Question-conditioned working reads with frozen language, prediction and policy heads."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import closed
from .address import question,read_model
from .backbone import choice_ids,file_id,resources
from .change import measure
from .curriculum import CUES
from .schedule import ASK,DAYS


@torch.inference_mode()
def ask(args):
    pipe,bridge,meta = closed.mount(args.model,args.adapter,args.threads)
    reader,description = read_model(args.reader,meta)
    memory = closed.read_only_state(args.path,bridge)
    t0 = time.perf_counter()
    tokens = choice_ids(pipe.tokenizer,DAYS)
    order = closed.permutation(len(memory))
    inverse = np.argsort(order)
    texts = ASK[args.split][0]
    q = [question(pipe,text) for text in texts]
    query_seconds = time.perf_counter()-t0
    outputs = {}
    for i,text in enumerate(texts):
        # Only the swap intervention uses the original order. The ordinary
        # system gets no target, role number, identity, past text or other question.
        shift = [int(inverse[j^(1 if i else 2)]) for j in order]
        original = reader(memory,q[i])
        cases = (("ordinary",original,True),
                 ("swap",reader(memory[shift],q[i]),True),
                 ("cut_read",original,False),
                 ("clear",reader(torch.zeros_like(memory),q[i]),True),
                 ("mean_query",reader(memory,reader.question_center[None]),True),
                 ("opposite_query",reader(memory,q[1-i]),True),
                 ("bypass",memory,True))
        runs = {}
        for name,s,enabled in cases:
            batch = []
            for block in s.split(4):
                batch.extend(closed.response(pipe,bridge,block,text+CUES["unlisted"],DAYS,tokens,enabled))
            runs[name] = batch
        outputs[str(i)] = dict(options=list(DAYS),runs=runs)
    return dict(versions=meta,memory=file_id(args.path),split=args.split,outputs=outputs,
                language_tokens=tokens,cue="unlisted",seconds=round(time.perf_counter()-t0,3),
                question_seconds=round(query_seconds,3),resources=resources(),program=file_id(closed.__file__),
                evaluator=file_id(__file__),reader=file_id(args.reader),description=description)


def score(ledger,results):
    if results["evaluator"]!=file_id(__file__) or results["description"]["adapter"]!=ledger["versions"]["adapter"]:
        raise ValueError("wrong reader protocol")
    output = closed.score(ledger,results)
    output.update({k:results[k] for k in ("evaluator","reader","description","question_seconds")})
    output["temporal"] = {name:measure(results,name) for name in results["outputs"]["0"]["runs"]}
    return output


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cmds = cli.add_subparsers(dest="task",required=True)
    a = cmds.add_parser("ask")
    for field in ("model","adapter","reader","path"):
        a.add_argument(field)
    a.add_argument("--split",choices=("dev","test"),default="dev")
    a.add_argument("--threads",type=int,default=1)
    s = cmds.add_parser("score")
    s.add_argument("ledger",type=Path)
    s.add_argument("answers",type=Path)
    args = cli.parse_args()
    out = ask(args) if args.task=="ask" else score(
        json.loads(args.ledger.read_text()),json.loads(args.answers.read_text()))
    print(json.dumps(out,indent=2,allow_nan=False))
