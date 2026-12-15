"""Executable, bounded predictions proposed by a theory, not rules of action.

A guard reads *only* pre-receipt fields. A prediction is a literal equality,
or a correspondence between quantities. Program names, values and possible
relations are supplied by the evidence and the proposing model. No dynamic
code execution, application profiles, inferred actor labels or scripted acts.
"""
from dataclasses import dataclass,asdict
import json
from itertools import combinations

from . import activities as a
from .conjecture import canonical,digest
from .theory_graph import phrase


def literal(value):
    if type(value) in (str,int,bool,float):
        return len(canonical(value))<=100 and "<|" not in str(value)
    return (type(value)==list and 1<=len(value)<=8 and all(
        type(x) in (int,float,bool) for x in value) and len(canonical(value))<=120)


def observables(data,prefix):
    fields = {}
    for k,v in data.items():
        if not k.isidentifier():
            continue
        if type(v)==dict:
            fields.update(observables(v,prefix+k+"."))
        elif literal(v):
            fields[prefix+k] = v
    return fields


def variables(request,receipt=None):
    """Expose structured input and effect parameters. No self-commentary."""
    x = request["value"]
    q = x["request"]
    body = observables({k:q[k] for k in ("tool","args") if k in q},"input.")
    if not receipt:
        return body
    y = receipt["value"]
    if (receipt["source"]!=a.REPORT or receipt["seq"]<=request["seq"] or
            y["order"]!=request["uid"] or x["planned"]!=y["effect"] or
            q["tool"]!=y["tool"]):
        raise ValueError("mispaired observation")
    if y["status"] in ("confirmed","failed"):
        body["return.status"] = y["status"]
    if y["status"]=="confirmed" and type(y.get("result"))==dict:
        body.update(observables(y["result"],"return."))
    return body


def equal(a,b):
    return canonical(a)==canonical(b)


@dataclass(frozen=True)
class Trial:
    ref: str
    order: int
    received: int|None
    family: str
    measurement: str
    prediction: str|None
    observed: str|None
    verdict: str
    period: str


@dataclass(frozen=True)
class Probe:
    theory: str
    version: str
    bound: int
    at: int
    condition: str
    field: str
    value: str|None
    correspondence: str|None
    meaning: str
    limit: str

    @classmethod
    def accept(cls,graph,key,examples,at,body):
        if not graph.active(key,at) or not examples:
            raise ValueError("requires a visible candidate and observations")
        old = graph.entries[key]
        expected = {"when","field","meaning","limit"}
        if type(body)!=dict or set(body) not in (expected|{"value"},expected|{"same"}):
            raise ValueError("provide one conditional test")
        condition = body["when"]
        if not isinstance(condition,dict) or not 1<=len(condition)<=5:
            raise ValueError("supply the proposed conditions")
        field = phrase(body["field"])
        if (not field.startswith("return.") or any(not k.startswith("input.") or not literal(v)
                for k,v in condition.items())):
            raise ValueError("outcomes cannot select their own test cases")
        exposed = set().union(*(sample.keys() for _,sample in examples))
        if not (condition.keys()<=exposed and field in exposed):
            raise ValueError("unobserved field")
        if "value" in body:
            if not literal(body["value"]):
                raise ValueError("a bounded measurement required")
            label,same = canonical(body["value"]),None
        else:
            label,same = None,phrase(body["same"])
            if same==field or same not in exposed:
                raise ValueError("unbound or tautological correspondence")
        return cls(key,old.seal,max(old.cutoff,max(i for i,_ in examples)),at,
                   canonical(condition),field,label,same,phrase(body["meaning"]),phrase(body["limit"]))

    @property
    def seal(self):
        return digest(asdict(self))

    def evaluate(self,graph,trace):
        if not graph.active(self.theory) or graph.entries[self.theory].seal!=self.version:
            raise ValueError("theory changed; reassessment required")
        guard = json.loads(self.condition)
        for request in trace.authors.values():
            if request["source"]!=a.ACTOR:
                continue
            before = variables(request)
            if not all(k in before and equal(before[k],v) for k,v in guard.items()):
                continue
            actual = trace.results.get(request["uid"])
            trial = variables(request,actual)
            reported = canonical(trial[self.field]) if self.field in trial else None
            predicted = self.value
            if self.correspondence in trial:
                predicted = canonical(trial[self.correspondence])
            verdict = ("unresolved" if reported is None or predicted is None else
                       "consistent" if reported==predicted else "counterexample")
            period = ("prefix" if request["seq"]<=self.bound else
                      "later_replay" if request["when"]<=self.at else "subsequent")
            yield Trial(self.seal,request["seq"],actual["seq"] if actual else None,
                        graph.entries[self.theory].family,self.field,predicted,reported,verdict,period)


def overlap(trials):
    """Only identical measured variables on the same occurrence are comparable."""
    for x,y in combinations(trials,2):
        if (x.order==y.order and x.measurement==y.measurement and x.ref!=y.ref and
                x.prediction is not None and y.prediction is not None and x.prediction!=y.prediction):
            yield dict(order=x.order,field=x.measurement,left=x.ref,right=y.ref)
