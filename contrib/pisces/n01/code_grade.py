"""Reconcile sealed predictions with actual temporary edits and independent references."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
from random import Random
import statistics
import time

import numpy as np
from safetensors.torch import load_file

from . import code_memory,code_scene,code_turn
from .backbone import file_id,resources
from .code_scene import check,checksum,files


def compact_index(source,budget):
    """A strong comparison. Explicit edges for all simple calls, capped by UTF-8 bytes."""
    tree = ast.parse(source)
    data = bytearray()
    for scope in tree.body:
        if not isinstance(scope,ast.FunctionDef):
            continue
        called = {c.func.id for c in ast.walk(scope) if isinstance(c,ast.Call) and isinstance(c.func,ast.Name)}
        for name in sorted(called):
            edge = (scope.name+" "+name+"\n").encode()
            if len(data)+len(edge)<=budget:
                data.extend(edge)
    return bytes(data)


def consult(summary,task):
    edges = {tuple(row.split()) for row in summary.decode().splitlines()}
    known = [(candidate,task.helper) in edges for candidate in task.options]
    return .5 if known[0]==known[1] else float(known[1])


def raw_summary(source,budget):
    """Uninterpreted head and tail of the original program."""
    raw = source.encode()
    if len(raw)<=budget:
        return raw
    return raw[:budget//2]+b"\n"+raw[-(budget-budget//2-1):]


def nearest(fragment,task):
    # Ordinary text baseline. Look for a mention of the caller before the helper.
    seq = code_memory.pieces(fragment.decode(errors="ignore"))
    latest,scores = {},[0.,0.]
    for i,text in enumerate(seq):
        if text in task.options:
            latest[text] = i
        if text==task.helper:
            for k,term in enumerate(task.options):
                if term in latest:
                    scores[k] = max(scores[k],1./(i-latest[term]))
    return .5 if scores[0]==scores[1] else float(scores[1]>scores[0])


def baselines(examples,cap):
    scores = {arm:[] for arm in ("caller_frequency","text","index","visible")}
    sizes = []
    for source,questions in examples:
        counts = Counter(code_memory.pieces(source))
        reduced = raw_summary(source,cap)
        edges = compact_index(source,cap)
        complete = compact_index(source,10**8)
        sizes.append((len(source.encode()),len(reduced),len(edges),len(complete)))
        for task in questions:
            left,right = (counts[k] for k in task.options)
            scores["caller_frequency"].append(.5 if left==right else float(right>left))
            scores["text"].append(nearest(reduced,task))
            scores["index"].append(consult(edges,task))
            scores["visible"].append(consult(complete,task))
    sizes = {label:dict(average=round(statistics.mean(group),3),maximum=max(group),median=statistics.median(group))
             for label,group in zip(("source","text","index","unlimited_index"),zip(*sizes),strict=True)}
    return scores,sizes


def metrics(scores,examples,cap):
    rows,partners,errors,longer = [],[],[],[]
    at = 0
    risk = []
    for source,questions in examples:
        batch = np.array(scores[at:at+len(questions)])
        truth = np.array([q.choice for q in questions])
        if len(batch)!=len(truth) or not np.logical_and(batch>=0,batch<=1).all():
            raise ValueError("vote shape")
        success = ((batch>.5)==truth)
        rows.append((int(success.sum()),len(truth)))
        partners.append([int(success[i] and success[t.partner]) for i,t in enumerate(questions) if t.partner>i])
        if len(source.encode())>cap:
            longer.append(rows[-1])
        errors.extend((batch-truth)**2)
        risk.extend(success[np.maximum(batch,1.-batch)>=.9])
        at += len(truth)
    if at!=len(scores):
        raise ValueError("unexpected votes")
    return (dict(success=sum(a for a,b in rows),attempts=at,paired=sum(map(sum,partners)),
                 pairs=sum(map(len,partners)),over_cap=[sum(k) for k in zip(*longer)] if longer else [0,0],
                 brier=float(np.mean(errors)),confident=len(risk),confident_errors=int(len(risk)-sum(risk)),
                 perfect=sum(a==b for a,b in rows),documents=len(rows)),
            np.array(rows))


def comparison(primary,other):
    indexes = np.random.default_rng(406117).integers(0,len(primary),size=(5000,len(primary)))
    difference = primary[:,0]-other[:,0]
    counts = primary[:,1]
    scores = difference[indexes].sum(1)/counts[indexes].sum(1)
    return dict(delta=float(difference.sum()/counts.sum()),interval=np.quantile(scores,[.025,.975]).tolist())


def attempt(examples,probabilities):
    facts = Counter()
    cursor = 0
    for source,problems in examples:
        for q in problems:
            selection = int(probabilities[cursor]>.5)
            passed,edits = check(source,q,selection)
            if passed!=(selection==q.choice):
                raise ValueError("disagreement between exercise and actual change")
            facts["compiled"] += 1
            facts["matching_trees"] += int(passed)
            facts["calls_changed"] += edits
            facts["empty_locations"] += int(not edits)
            cursor += 1
    return dict(facts)


def validate(root,plan,reader,writer,values):
    if (any(row["source"]!=file_id(code_turn.__file__) or row["reader"]!=file_id(code_memory.__file__)
            for row in (reader,writer)) or reader["phase"]!="later" or writer["phase"]!="read"
            or any(reader[k]!=writer[k] for k in ("width","network","salt","n"))
            or writer["prior"] is not None or reader["prior"]!=writer["output"]
            or plan["materials"]!={"text":writer["current"],"after":reader["current"]}
            or file_id(values)!=reader["output"] or plan["source"]!=file_id(code_scene.__file__)):
        raise ValueError("mismatched source, impression or answer")
    material = list(files(root,plan["split"],plan["seed"]))
    Random(plan["seed"]).shuffle(material)
    for k,data in (("text",[s for s,q in material]),("after",[[p.visible() for p in q] for s,q in material])):
        if checksum(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode())!=plan["materials"][k]:
            raise ValueError("different anonymous material")
    return material


def run(args):
    start = time.monotonic()
    plan,reader,writer = [json.loads(p.read_bytes()) for p in (args.plan,args.reader,args.writer)]
    programs = validate(args.root,plan,reader,writer,args.values)
    cap = writer["bytes"]
    refs,sizes = baselines(programs,cap)
    output = load_file(args.values)
    if set(output)!={"same","other","empty"}:
        raise ValueError("missing intervention")
    methods = dict(**{k:v.tolist() for k,v in output.items()},**refs)
    evaluations = {k:metrics(vals,programs,cap) for k,vals in methods.items()}
    actual = attempt(programs,methods["same"])
    return dict(source=file_id(__file__),plan=plan,reader=reader,writer=writer,sizes=sizes,actions=actual,
                scores={k:v[0] for k,v in evaluations.items()},
                paired={k:comparison(evaluations["same"][1],v[1]) for k,v in evaluations.items() if k!="same"},
                seconds=time.monotonic()-start,resources=resources(),
                limits="Predicted one of two possible callers. An editor applied the rename. Compiled and compared trees, no execution.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("root","plan","writer","reader","values"):
        cli.add_argument(field,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
