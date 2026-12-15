"""A bounded language of relations between two *observable* objects.

A proposed invariant is only about which measured attributes are equal.
Keep the full set of compatible functions, including ones that agree now
but disagree on later comparisons. No application types or action rules.
"""
from dataclasses import dataclass
from itertools import combinations,product
import math

from .basis import name
from .concepts import Hypothesis
from .conjecture import digest
from .induction import describe


REVISION = "pair-equality-2/v1"
SAME = "未变"
CHANGED = "改变"


@dataclass(frozen=True)
class Sample:
    uid: str
    values: tuple
    ok: bool


def contrasts(anchor,row):
    if not 2<=len(anchor)<=6 or len(row)!=len(anchor):
        raise ValueError("need two complete views of two to six attributes")
    return tuple(SAME if name(x)==name(y) else CHANGED for x,y in zip(anchor,row,strict=True))


def expressions(fields):
    """An atom, or a pair with and/or. Also include constant predictions."""
    atoms = [("is",key,level) for key in sorted(fields) for level in (SAME,CHANGED)]
    yield from atoms
    for x,y in combinations(atoms,2):
        if x[1]!=y[1] or x[1]==min(fields):
            yield ("and",x,y)
            yield ("or",x,y)


def domain(problem):
    if not 2<=len(problem.fields)<=6:
        raise ValueError("outside finite comparison scope")
    return tuple(product((SAME,CHANGED),repeat=len(problem.fields)))


def predict(forecasts,weights):
    return tuple(math.fsum(w*x for w,x in zip(weights,column,strict=True))
                 for column in zip(*forecasts,strict=True))


def best(probs):
    if not probs or max(probs)<=.5+1.e-8:
        return None
    return max(range(len(probs)),key=probs.__getitem__)


def reduction(distribution,p,patterns,trial):
    """One additional observation, on the same scale as induction.experiment."""
    def errors(column):
        by_pair = [[0.,0.],[0.,0.]]
        for law,w in zip(distribution,p,strict=True):
            by_pair[law[trial]][law[column]] += w
        a,b = by_pair
        return min(a[0]+b[0],a[1]+b[1])-min(a)-min(b)
    return max(0.,math.fsum(errors(i) for i in range(patterns))/patterns)


def evaluate(problem,rows,options,neural,price=0.,limit=256):
    """Filter by receipts only. Use neural tendencies as search preferences.

    On equally costly reversible trials, score a strategy by its errors on
    independent objects with a uniform distribution over equality patterns.
    Training distribution and real users need not have these frequencies.
    """
    possible = domain(problem)
    if (not 1<=len(rows)<=24 or not 1<=len(options)<=12 or len(neural)!=len(options)
            or any(not isinstance(r,Sample) or type(r.ok)!=bool or r.values not in possible for r in rows)
            or len({name(r.uid) for r in rows})!=len(rows) or any(x not in possible for x in options)
            or any(type(p) not in (int,float) or not 0<=p<=1 for p in neural)
            or type(price) not in (int,float) or not 0<=price<=1
            or type(limit)!=int or not 0<=limit<=256):
        raise ValueError("a finite set of grounded contrasts and comparable probabilities is required")
    rules = tuple(expressions(problem.fields))
    accepted = {}
    rejects = {}
    equivalent = 0
    for expr in rules[:limit]:
        h = Hypothesis(describe(expr),expr)
        adverse = next((r.uid for r in rows if h.result(problem,r.values)!=r.ok),None)
        if adverse is not None:
            rejects[adverse] = rejects.get(adverse,0)+1
            continue
        truth = tuple(h.result(problem,x) for x in possible)
        if truth in accepted:
            equivalent += 1
        else:
            accepted[truth] = h
    conflicts = [(x.uid,y.uid) for x,y in combinations(rows,2) if x.values==y.values and x.ok!=y.ok]
    meta = dict(checker=REVISION,examined=min(limit,len(rules)),total=len(rules),patterns=len(possible),
                covered=len({x.values for x in rows}),equivalent=equivalent,stories=len(accepted),
                rejected_by=rejects,conflicts=conflicts,neural=neural,unconstrained=best(neural))
    if limit<len(rules) or not accepted:
        status = "unfinished" if limit<len(rules) else "incompatible" if conflicts else "unrepresented"
        return dict(meta,status=status,choice=None,investigate=None)
    # The same offered pattern never contributes multiple votes to the prior.
    seen = sorted(set(options))
    odds = [math.fsum(p for p,x in zip(neural,options) if x==v)/options.count(v) for v in seen]
    views = [tuple(row[possible.index(x)] for x in options) for row in accepted]
    agreement = [math.fsum(p if row[possible.index(x)] else 1.-p for x,p in zip(seen,odds))/len(seen)
                 for row in accepted]
    # Retain support for disconfirmed intuitions' competitors even at 0 or 1.
    strength = [1.+2.*a for a in agreement]
    weights = tuple(a/math.fsum(strength) for a in strength)
    current = predict(views,weights)
    uniform = (1./len(views),)*len(views)
    plain = predict(views,uniform)
    # Compute the value of a trial on *other objects*, not on the trial
    # itself. Duplicate the inspected signature as a new future object.
    def plan(p):
        gains = [reduction(accepted,p,len(possible),possible.index(x)) for x in options]
        j = max(range(len(gains)),key=gains.__getitem__)
        return gains,j if gains[j]>price+1.e-8 else None
    gains,probe = plan(weights)
    uni_gains,uni_probe = plan(uniform)
    disputed = [i for i,c in enumerate(zip(*views)) if len(set(c))==2]
    opposed = [i for i,(p,q) in enumerate(zip(current,neural))
               if (p-.5)*(q-.5)<-1.e-8]
    laws = [dict(id=digest([REVISION,h.definition]),concept=h.concept,
                 definition=h.definition) for h in accepted.values()]
    return dict(meta,status="competing" if len(accepted)>1 else "supported_here",disputed=disputed,
                opposed=opposed,models=laws,forecasts=views,weights=weights,success=current,
                explicit=plain,choice=best(current),explicit_choice=best(plain),price=price,
                investigate=probe,gains=gains,explicit_probe=uni_probe,explicit_gains=uni_gains)
