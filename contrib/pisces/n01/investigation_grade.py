"""Bind proposed experiments to real search effects and independently held actions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import time

import torch

from . import investigation,investigation_reader,manual
from .backbone import file_id,resources
from .discovery import Experience
from .discovery_actor import allocate,decide,impressions,recollect
from .discovery_fit import restore
from .discovery_room import Table
from .discovery_study import audit
from .discovery_tools import Folder


def inspect_choice(probe,forecast,question,item,inputs,predict):
    # Only the live search is made before the new belief. It has not
    # been tested on either suggested interface or future file tasks.
    model = recollect(inputs,.18)[0]
    seen = (*item.visible.past,*item.visible.recent)
    novel = probe is not None and probe not in seen
    committed = novel and forecast[0]!=forecast[1]
    returned = None
    if committed:
        expectation = predict([probe])[0]
        with Folder() as app:
            returned = app.contains(probe,item.live)
        model.observe(Experience(1002,expectation,returned))
    return model.mass,dict(proposed=probe is not None,new=novel,attempted=committed,
                           proposal=asdict(probe) if probe else None,expect=forecast,
                           received=returned,identified=int(model.mass.argmax())==item.live)


def propose(inputs,item,question,answers,predict):
    methods = {"quiet":(None,None)}
    # A single query from a pre-existing menu as another baseline.
    action = allocate(inputs,recollect(inputs,.18),set(),"variance",Random(42))
    if action is None or action[0]!=0:
        raise ValueError("menu baseline")
    slot = action[1]
    old = inputs[0].options[slot]
    opinions = tuple(bool(old[k]>.5) for k in question.hypotheses)
    methods["menu"] = (item.visible.options[slot],opinions)
    for mode in ("manual","prior"):
        pair = investigation.parse(answers[mode]["text"],question)
        methods[mode] = pair if pair is not None else (None,None)
    return {mode:inspect_choice(probe,pred,question,item,inputs,predict)
            for mode,(probe,pred) in methods.items()},methods


def evaluate(item,question,inputs,answers,predict):
    states,methods = propose(inputs,item,question,answers,predict)
    # Later observations first appear after every proposal is closed.
    vectors = predict(list(item.future))[None]
    decisions = {key:decide(mass[None],vectors) for key,(mass,_) in states.items()}
    results = {}
    for key,(p,choice) in decisions.items():
        with Table([item]) as lab:
            results[key] = lab.execute(choice)[0]
    truth,_ = audit([item],predict)
    stats = {}
    for key,(_,details) in states.items():
        probe,pred = methods[key]
        p,choice = decisions[key]
        receipts = results[key]
        success = 0
        for j,selected in enumerate(choice[0]):
            if selected==2:
                if receipts[j] is not None:
                    raise ValueError("fabricated execution")
                success += int(not truth[0,j].any())
            else:
                if receipts[j]!=bool(truth[0,j,selected]):
                    raise ValueError("receipt did not correspond")
                success += int(receipts[j])
        diagnostic = None
        if details["attempted"]:
            with Folder() as app:
                diagnostic = tuple(app.contains(probe,engine) for engine in question.hypotheses)
        stats[key] = dict(**details,contrast=diagnostic,
                          discriminates=diagnostic is not None and diagnostic[0]!=diagnostic[1],
                          verified=diagnostic is not None and pred==diagnostic,
                          brier=float((p-truth.float()).square().mean()),found=sum(r is True for r in receipts),
                          success=success,scheduled=len(receipts))
    return dict(in_pair=item.live in question.hypotheses,arms=stats)


def total(records):
    summary = {}
    for mode in records[0]["arms"]:
        rows = [r["arms"][mode] for r in records]
        counts = {k:sum(int(r[k]) for r in rows) for k in ("proposed","new","attempted","identified",
                                                        "discriminates","verified","found","success","scheduled")}
        counts["mean_brier"] = sum(r["brier"] for r in rows)/len(rows)
        summary[mode] = counts
    return summary


def run(args):
    start = time.monotonic()
    torch.set_num_threads(1)
    setup,release,book,answer = [json.loads(file.read_bytes()) for file in
                               (args.setup,args.questions,args.guide,args.responses)]
    digest = file_id(args.questions)
    if (setup["source"]!=file_id(investigation.__file__) or answer["source"]!=file_id(investigation_reader.__file__)
            or file_id(args.weights)!=setup["weights"] or file_id(args.guide)!=answer["guide"]
            or any(record["questions"]!=digest for record in (setup,book,answer))):
        raise ValueError("unaligned reader or exercise")
    keys = {key for q in release for _,key in q["public"]}
    original = manual.read(keys,args.cache,False)
    if any(original[k]!=book[k] for k in ("sources","items")):
        raise ValueError("unverified reference")
    model,vocab,meta = restore(args.weights)
    def predict(text):
        return impressions(model,vocab,meta["scale"],text)
    cases = []
    for idx,public,responses in zip(setup["selected"],release,answer["answers"],strict=True):
        seed = setup["seed"]+idx
        question,inputs,_ = investigation.encounter(seed,setup["split"],predict)
        if question is None or json.loads(json.dumps(investigation.released(question)))!=public:
            raise ValueError("failed to reproduce discrepancy")
        for mode in ("manual","prior"):
            prompt = investigation_reader.instruction(public,book["items"],mode=="manual")
            if responses[mode]["prompt"]!=manual.digest(prompt.encode()):
                raise ValueError("wrong documentation condition")
        item = investigation.face(seed,setup["split"])
        cases.append(evaluate(item,question,inputs,responses,predict))
    return dict(program=file_id(__file__),setup=setup,reader=file_id(args.responses),
                model=answer["base"]["model"],language_seconds=answer["elapsed"],sources=book["sources"],
                interventions=total(cases),in_pair=sum(r["in_pair"] for r in cases),n=len(cases),
                cases=cases,resources=resources(),elapsed=time.monotonic()-start)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("weights","setup","questions","guide","responses","cache"):
        cli.add_argument(name,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
