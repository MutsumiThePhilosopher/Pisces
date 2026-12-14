"""Re-estimate the value of voluntary exploration after changing an encoder.

Only earlier synthetic training streams are sampled. No original model
checkpoint is loaded. Each training exposure is random, with task value
measured using the same recipient that will later deploy the policy.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from safetensors.torch import save_file
import torch

from .backbone import file_id,resources
from .encounters import pool
from .idle_fit import evaluate,restore,train,versions
from .idle_runtime import World
from .idle_scene import generate
from .resident import Resident


class Rehearsal(World):
    """Precompute fixed features in the offline trainer, never in deployment."""
    def __init__(self,agent,split):
        obs,queries = pool(split)
        self.resolver = agent.decoder
        self.memory = self.resolver.memory
        self.index = {text:i for i,text in enumerate(obs+queries)}
        live = agent.vector(obs)
        later = agent.vector(queries,question=True)
        self.obs = torch.cat([live,torch.full_like(later,torch.nan)])
        self.queries = torch.cat([torch.full_like(live,torch.nan),later])


def run(args):
    start = time.perf_counter()
    if args.output.exists():
        raise FileExistsError("retain previous policy")
    torch.set_num_threads(1)
    agent = Resident(args.adapter,args.table,args.tokenizer,args.resolver)
    original,prior = restore(args.inquiry,args.resolver)
    sender = Rehearsal(agent,"fit")
    histories = list(generate("fit",prior["train_seed"],prior["histories"]))
    signals,chosen,gain,seen = sender.collect(histories,prior["train_seed"]+53)
    model,curve = train(signals,chosen,gain,seen,prior["steps"],prior["seed"])
    config = dict(files=versions(),source=file_id(__file__),resolver=file_id(args.resolver),
                  width=prior["width"],channels=prior["channels"],seed=prior["seed"],
                  incumbent=file_id(args.inquiry),resident=agent.identity,
                  train_seed=prior["train_seed"],histories=len(histories),steps=prior["steps"],
                  visits=int(seen.sum()),utility=dict(Counter(gain.tolist())),
                  exposure="Matched training opportunities. Delayed utility on two later official calendar questions.")
    save_file(model.state_dict(),str(args.output),metadata={"protocol":json.dumps(config)})
    trained,_ = restore(args.output,args.resolver)
    del sender,histories,signals
    dev = Rehearsal(agent,"dev")
    reports = {}
    for label,policy in (("original",original),("matched",trained)):
        reports[label] = {}
        actions = {}
        for command in ("mixed","conflict","resolved","aligned","invisible","refused","expensive"):
            cases = list(generate("dev",prior["trial_seed"],prior["dev"],command))
            results,actual = evaluate(dev,policy,cases,command,prior["fee"],prior["trial_seed"]+53)
            reports[label][command] = results
            actions[command] = actual
        if not torch.equal(actions["aligned"],actions["invisible"]):
            raise ValueError("decisions depend on hidden facts")
    return dict(protocol=config,development=reports,train=curve,elapsed=time.perf_counter()-start,
                resources=resources(),checkpoint=file_id(args.output))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for item in ("adapter","table","tokenizer","resolver","inquiry","output"):
        cli.add_argument(item,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
