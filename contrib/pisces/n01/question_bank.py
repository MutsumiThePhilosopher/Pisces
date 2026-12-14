"""Seal synthetic options for two independent forecasts before examining outcomes."""
import argparse
import json
from pathlib import Path
from random import Random

import torch

from . import investigation,opinion,own_probe
from .backbone import file_id
from .discovery_actor import impressions
from .discovery_fit import restore


SEED = 880901


def actor(path):
    model,vocabulary,setup = restore(path)
    return lambda rows:impressions(model,vocabulary,setup["scale"],rows)


def variants(menu,seed):
    old = (*menu.past,*menu.recent)
    used = {x.target for x in (*old,*menu.options)}
    proposals = own_probe.compose(old,Random(seed),128)
    return tuple(x for x in proposals if x.target not in used)[:12]


def public(pair,options):
    return [list(pair),[[x.target,x.expression] for x in options]]


def benchmark(solution,questions,predict):
    if (solution["source"]!=file_id(investigation.__file__) or not 1<=len(questions)<=15
            or solution["split"] not in ("test","dev")
            or opinion.METHODS!=tuple(x[0] for x in investigation.PUBLIC)):
        raise ValueError("unverified topics or interface order")
    for i,(index,topic) in enumerate(zip(solution["selected"],questions,strict=True)):
        number = solution["seed"]+index
        question,inputs,_ = investigation.encounter(number,solution["split"],predict)
        if question is None or json.loads(json.dumps(investigation.released(question)))!=topic:
            raise ValueError("question mismatch")
        item = investigation.face(number,solution["split"])
        options = variants(item.visible,SEED+i)
        if not options:
            raise ValueError("include empty cases in overall results")
        yield question,inputs,item,options


def run(args):
    torch.set_num_threads(1)
    setup = json.loads(args.setup.read_bytes())
    if setup["weights"]!=file_id(args.model) or setup["questions"]!=file_id(args.questions):
        raise ValueError("wrong selection weights or historical material")
    tasks = benchmark(setup,json.loads(args.questions.read_bytes()),actor(args.model))
    data = [public(q.hypotheses,options) for q,_,_,options in tasks]
    prompts = opinion.expand(data)
    with args.output.open("x") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
    return dict(source=file_id(__file__),setup=file_id(args.setup),output=file_id(args.output),
                seed=SEED,topics=len(data),sizes=[len(t[1]) for t in data],predictions=len(prompts))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("model","setup","questions","output"):
        cli.add_argument(key,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
