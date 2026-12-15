"""Paired analysis and a transparent constraint-family reference for the SQL experiment."""
from collections import Counter
from math import comb
import json
from pathlib import Path
from random import Random

from .registration import measure,rows


def exact(past,receipts,current):
    """Explicitly supply the hypothesis class: one unknown attribute must be unique.

    This finite oracle deliberately knows more than a language-only reader.
    It receives no private index, schema-specific rule or later outcome.
    """
    if (len(receipts)!=len(past.offered) or set(past.fields)!=set(current.fields)
            or not all(type(hit)==bool for hit in receipts)):
        raise ValueError("unmatched evidence")
    possible = [name for k,name in enumerate(past.fields) if all(
        (past.first[k]!=trial[k])==ok for trial,ok in zip(past.offered,receipts,strict=True))]
    if not possible:
        return None,"contradiction",()
    indices = [current.fields.index(f) for f in possible]
    scores = [sum(item[k]!=current.first[k] for k in indices)/len(indices) for item in current.offered]
    if max(scores)<1 or scores.count(max(scores))!=1:
        return None,"unsettled",tuple(scores)
    return scores.index(1.),"choice",tuple(scores)


def reference(cases):
    tally = Counter()
    hit = []
    for item in cases:
        observed = measure(item.past,item.column)
        select,state,_ = exact(item.past,observed,item.current)
        receipt = measure(item.current,item.column)
        success = select is not None and receipt[select]
        hit.append(int(success))
        tally[state] += 1
    return dict(counts=dict(tally),success=sum(hit),both=sum(a*b for a,b in zip(hit[::2],hit[1::2])),
                correct="".join(map(str,hit)))


def paired(series,other,*,seed=15357,repeats=10000):
    if (not series or len(series)!=len(other) or len(series)%2 or any(x not in "01" for x in series+other)):
        raise ValueError("one binary result for each member of an intact pair")
    def both(items):
        return [int(items[i:i+2]=="11") for i in range(0,len(items),2)]
    differences = [x-y for x,y in zip(both(series),both(other))]
    n = len(differences)
    wins,losses = (differences.count(s) for s in (1,-1))
    m = wins+losses
    probability = min(1.,2*sum(comb(m,k) for k in range(min(wins,losses)+1))/(2**m))
    rng = Random(seed)
    samples = sorted(sum(rng.choices(differences,k=n))/n for _ in range(repeats))
    return dict(backgrounds=n,wins=wins,losses=losses,ties=n-m,difference=sum(differences)/n,
                percentile95=[samples[int(repeats*.025)],samples[int(repeats*.975)]],
                exploratory_two_sided=probability)


def analysis(data):
    seed,train,warm,steps,pairs,count,batch = data["protocol"]["settings"]
    result = {}
    for split,shift in [("dev",2),("hold",3)]:
        exercise = list(rows(split,seed+shift,count,reorder=split=="hold"))
        oracle = reference(exercise)
        block = data["groups"][split]
        matrix = dict(block["choices"],given_family=oracle["correct"])
        comparisons = {other:paired(matrix["latent"],column) for other,column in matrix.items()
                       if other!="latent"}
        result[split] = dict(explicit=oracle,relative_to=comparisons,
                             language_over_text=paired(matrix["native"],matrix["retrieval"]),
                             language_over_cut=paired(matrix["native"],matrix["cut"]),
                             combined_over_forecast=paired(matrix["combined"],matrix["forecast"]))
    return dict(groups=result,limits="Exploratory, matched background as unit. Few application labels, shared constraint family. No generalization guarantee.")


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    print(json.dumps(analysis(json.loads(p.parse_args().data.read_bytes())),allow_nan=False,indent=2))
