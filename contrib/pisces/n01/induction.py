"""Finite, domain-independent search for falsifiable conditions.

Build expressions from the current rows. The grammar is shared with the
free proposer. Equal predictions on all currently visible inputs are one
behavior for prioritization, not multiple sources of confirmation.
"""
from dataclasses import dataclass
from itertools import combinations
import math

from .concepts import Hypothesis


def describe(term):
    op,x,*ys = term
    if op=="not":
        return "非("+describe(x)+")"
    y, = ys
    if op=="eq":
        return x+" 等于 "+y
    if op=="is":
        return x+" 为「"+y+"」"
    return "("+describe(x)+(" 且 " if op=="and" else " 或 ")+describe(y)+")"


def complexity(expr):
    if expr[0]=="eq":
        return 1
    if expr[0]=="is":
        return 2
    return 1+sum(complexity(v) for v in expr[1:])


@dataclass(frozen=True)
class Search:
    hypotheses: tuple
    forecasts: tuple
    examined: int
    matches: int
    groups: int
    completed: bool


def synthesize(problem,known,options,limit=8192,retain=12):
    """Full atomic frontier, negation, two-atom conjunctions and disjunctions.

    Sort by description length before coalescing predictions. Representatives
    can prove wrong on *new* data. No exposure to the later action results.
    """
    if (not 1<=len(known)<=24 or not 1<=len(options)<=24 or type(limit)!=int
            or not 0<=limit<=65536 or not 1<=retain<=12):
        raise ValueError("invalid search budget")
    problem.rows(known)
    fields = sorted(problem.fields)
    examples = [tuple(item) for item,_ in known]
    truth = tuple(ok for _,ok in known)
    if len(set(truth))<2:
        raise ValueError("no observed variation")
    trial = examples+[tuple(v) for v in options]
    if any(len(row)!=len(fields) or not all(type(k)==str and k for k in row) for row in trial):
        raise ValueError("bad window")
    leaves = [("eq",x,y) for x,y in combinations(fields,2)]
    for f in fields:
        # Literal candidates come from measurements, not from future labels.
        values = sorted({item[problem.fields.index(f)] for item in examples})
        leaves.extend(("is",f,value) for value in values)
    atoms = sorted(leaves+[("not",x) for x in leaves],key=lambda x:(complexity(x),x))
    def generate():
        yield from atoms
        for left,right in combinations(atoms,2):
            yield ("and",left,right)
            yield ("or",left,right)
    ranked = {}
    accepted = count = 0
    for expr in generate():
        if count>=limit:
            break
        count += 1
        h = Hypothesis("?",expr)
        if any(h.result(problem,x)!=y for x,y in known):
            continue
        accepted += 1
        signature = tuple(h.result(problem,x) for x in options)
        key = complexity(expr),expr
        if signature not in ranked or key<ranked[signature]:
            ranked[signature] = key
    complete = count==len(atoms)**2
    chosen = sorted((key,row) for row,key in ranked.items())[:retain]
    models = tuple(Hypothesis(describe(expr),expr) for (_,expr),_ in chosen)
    return Search(models,tuple(row for _,row in chosen),count,accepted,len(ranked),complete)


def prior(scores,count):
    """Redistribute abstention only over this finite study, never as a global claim."""
    if scores is None:
        return (1./count,)*count
    from .interpretation import check_mass
    check_mass(scores,count+1)
    return tuple(v+scores[-1]/count for v in scores[:-1])


def question(problem,known,models):
    """Ask the same reference backbone to rank newly created, testable meanings."""
    from .reference import Query
    return Query(tuple(h.concept for h in models),problem.show(known),
                 "这些说法都符合已见结果。用你的常识，哪个条件最可能解释其他记录中的操作成功？"
                 "请选择值得优先检验的猜想。")


def document(problem,known,options,reader,cost):
    if type(cost) not in (int,float) or not 0<=cost<=1:
        raise ValueError("invalid price for an experiment")
    if len({ok for _,ok in known})<2:
        return dict(status="insufficient_variation")
    batch = synthesize(problem,known,options)
    models = batch.hypotheses
    meta = dict(tested=batch.examined,matches=batch.matches,patterns=batch.groups,
                complete=batch.completed,retained=len(models))
    if not models or not batch.completed:
        return dict(**meta,status="unrepresented" if not models and batch.completed else "unfinished")
    query = question(problem,known,models)
    scores = tuple(reader(query)) if reader else None
    weights = prior(scores,len(models))
    result = experiment(batch.forecasts,weights,cost)
    return dict(**meta,status="ranked",concepts=query.candidates,forecasts=batch.forecasts,
                question=query.key(),model=reader.revision if reader else None,
                scores=scores,weights=weights,decision=result)


def assess(models,rows,options,problem,weights):
    errors = [[r.uid for r in rows if h.result(problem,r.values)!=r.ok] for h in models]
    predictions = [[h.result(problem,x) for x in options] for h in models]
    active = [i for i,fail in enumerate(errors) if not fail]
    total = math.fsum(weights[k] for k in active)
    if not active:
        return dict(active=[],errors=errors,forecasts=predictions,success=[],posterior=[])
    probabilities = ([weights[k]/total for k in active] if total else [1./len(active)]*len(active))
    score = [math.fsum(p*int(predictions[k][i]) for k,p in zip(active,probabilities))
             for i in range(len(options))]
    return dict(active=active,errors=errors,forecasts=predictions,success=score,posterior=probabilities)


def experiment(forecasts,weights,cost):
    """Expected reduction in binary prediction error, excluding the inspected row.

    The next request is assumed uniform on the other offered rows. No empirical
    claim about real frequencies is implied. This is a single-probe value.
    """
    if (not forecasts or len(forecasts)!=len(weights) or not forecasts[0]
            or any(len(f)!=len(forecasts[0]) or any(type(x)!=bool for x in f) for f in forecasts)
            or any(not math.isfinite(w) or w<0 for w in weights)
            or not math.isclose(math.fsum(weights),1.,abs_tol=1.e-6)
            or type(cost) not in (int,float) or not 0<=cost<=1):
        raise ValueError("a bounded comparable experiment is required")
    n = len(forecasts[0])
    def error(keep,index):
        counts = [math.fsum(w for i,(r,w) in enumerate(zip(forecasts,weights))
                           if i in keep and r[index]==x) for x in (False,True)]
        return min(counts)
    active = tuple(range(len(weights)))
    gains = []
    splits = []
    for j in range(n):
        yes,no = [[i for i in active if forecasts[i][j]==x] for x in (True,False)]
        splits.append(bool(yes and no))
        benefit = math.fsum(error(active,k)-error(yes,k)-error(no,k)
                            for k in range(n) if k!=j)/max(1,n-1)
        gains.append(max(0.,benefit))
    choice = max(range(n),key=gains.__getitem__)
    return dict(gains=gains,split=splits,cost=cost,choice=choice if gains[choice]>cost+1.e-8 else None)
