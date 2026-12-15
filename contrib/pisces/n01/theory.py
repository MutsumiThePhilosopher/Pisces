"""Check empirical functional dependencies on a bounded set of *actual* trials.

The limited language here is "within a declared window, equal values of
observable k imply equal binary results for this operation". A different k
does not imply a different result. A finite check is never a universal proof.
All identifiers are local to observations. No vocabulary of activities,
objects, fields, or mappings between them is part of the checker.
"""
from dataclasses import asdict,dataclass
from itertools import combinations
import json

from .basis import Atom,Record,Support,name,timepoint
from .conjecture import Problem,canonical,digest


STAMP = "bounded-dependency-v1"


@dataclass(frozen=True)
class Trial:
    uid: str
    row: str
    values: tuple[str,...]
    ok: bool
    origin: str


@dataclass(frozen=True)
class Check:
    field: str
    state: str
    same: tuple[tuple[str,str],...]
    contradictions: tuple[tuple[str,str],...]
    covered: int
    tested: int
    total: int
    values: int
    unseen: int


def check(problem,field,rows,limit=512):
    """Check every overlapping pair up to budget. Witnesses name both receipts."""
    if field not in problem.fields or type(limit)!=int or not 0<=limit<=65536:
        raise ValueError("bad hypothesis or budget")
    col = problem.fields.index(field)
    by_origin = {}
    for event in rows:
        if (not isinstance(event,Trial) or type(event.ok)!=bool or len(event.values)!=len(problem.fields)
                or not all(name(x) for x in event.values)):
            raise ValueError("uninterpretable measurement")
        if event.origin in by_origin:
            old = by_origin[event.origin]
            if (old.row,old.values,old.ok)!=(event.row,event.values,event.ok):
                raise ValueError("ambiguous versions of a single observation")
            continue
        by_origin[name(event.origin)] = event
    n = len(by_origin)
    tested,total = 0,n*(n-1)//2
    good,bad,covered = [],[],set()
    for left,right in combinations(by_origin.values(),2):
        if tested>=limit:
            break
        tested += 1
        if left.values[col]!=right.values[col]:
            continue
        if left.ok!=right.ok:
            bad.append((left.uid,right.uid))
        elif left.row!=right.row and left.values!=right.values:
            # A retry against the same description need not be a distinct case.
            good.append((left.uid,right.uid))
        covered.update((left.uid,right.uid))
    size = len({row.values[col] for row in by_origin.values()})
    state = ("counterexample" if bad else "unfinished" if tested<total else
             "consistent_here" if good else "untested")
    return Check(field,state,tuple(good),tuple(bad),len(covered),tested,total,size,n-len(covered))


def forecast(problem,field,rows,values):
    """Use only a positive match. Ambiguity and missing coverage remain distinct."""
    idx = problem.fields.index(field)
    if len(values)!=len(problem.fields):
        raise ValueError("different interface")
    selected = {}
    for r in rows:
        if r.values[idx]==values[idx]:
            selected.setdefault(r.origin,r)
    outcomes = {r.ok for r in selected.values()}
    ok = next(iter(outcomes)) if len(outcomes)==1 else None
    return dict(ok=ok,receipts=tuple(r.uid for r in selected.values()),
                status="conflict" if len(outcomes)>1 else "matched" if outcomes else "unknown")


def declaration(uid,now,problem,at):
    if not isinstance(problem,Problem):
        raise ValueError("operator description required")
    return Record(uid,uid,now,("self",),"observation",
                  canonical(["scope",timepoint(at),asdict(problem)]),speaker=STAMP)


def data(event,kind):
    if event is None or event.speaker!=STAMP:
        raise ValueError("a visible study record is required")
    fields = json.loads(event.content)
    if type(fields)!=list or not fields or fields[0]!=kind:
        raise ValueError("record has wrong type")
    return fields[1:]


def fieldwork(history,context,known=None):
    event = history.read(name(context),known=known)
    at,raw = data(event,"scope")
    if history.available(context,at,known=known) is None:
        raise ValueError("scope withdrawn")
    spec = Problem(raw["scope"],raw["action"],tuple(raw["fields"]))
    return spec,at


def observe(history,context,uid,now,values,viewers=("self",)):
    spec,at = fieldwork(history,context)
    if (len(values)!=len(spec.fields) or not all(name(x) for x in values) or
            "self" not in viewers or len(viewers)>12):
        raise ValueError("explicit, complete measurements and audience required")
    return Record(uid,uid,now,tuple(viewers),"observation",canonical(["row",context,values]),speaker=STAMP)


def row(history,context,at,uid,known=None):
    old,values = data(history.available(name(uid),at,known=known),"row")
    if old!=context:
        raise ValueError("out of scope")
    return tuple(values)


def receipt(history,context,uid,now,subject,ok,origin=None):
    spec,at = fieldwork(history,context)
    row(history,context,at,subject)
    if type(ok)!=bool:
        raise ValueError("a real result is required")
    return Record(uid,uid if origin is None else origin,now,("self",),"receipt",
                  canonical(["trial",context,subject,ok]),speaker=STAMP)


def entries(history,context,at,kind,known=None):
    horizon = history.version if known is None else timepoint(known)
    if horizon>history.version:
        raise ValueError("no future observation")
    for event in history.events[:horizon]:
        if event.speaker!=STAMP:
            continue
        tag,key,*rest = json.loads(event.content)
        if tag==kind and key==context and history.available(event.uid,at,known=horizon):
            yield event,rest


def measurements(history,context,known=None):
    problem,at = fieldwork(history,context,known)
    seen = {}
    for event,(uid,ok) in entries(history,context,at,"trial",known):
        if history.available(uid,at,known=known) is None:
            continue
        item = Trial(event.uid,uid,row(history,context,at,uid,known),ok,event.origin)
        prior = seen.setdefault(event.origin,item)
        if (prior.row,prior.values,prior.ok)!=(item.row,item.values,item.ok):
            raise ValueError("a retransmission must preserve the original result")
    return tuple(seen.values())


def key(context,field):
    """This predicate concerns permission to *use a hypothesis*, not external truth."""
    return Atom("admissible-in-test",(name(context),name(field)),mode=STAMP)


def review(history,context,limit=512,known=None):
    problem,at = fieldwork(history,context,known)
    rows = measurements(history,context,known)
    return tuple(check(problem,k,rows,limit) for k in problem.fields)


def findings(history,context,now,budget=512):
    """Evidence for and against the use of a rule. Each distinct path cites its own roots."""
    problem,at = fieldwork(history,context)
    rows = measurements(history,context)
    if len(rows)>24:
        raise ValueError("working set full")
    by_id = {t.uid:t for t in rows}
    groups = {}
    for report in review(history,context,budget):
        for polarity,pairs in ((False,report.contradictions),(True,report.same)):
            if polarity and report.tested!=report.total:
                continue
            for pair in pairs:
                atom = key(context,report.field)
                groups.setdefault(pair,[]).append(Support(atom if polarity else atom.opposite(),at,at+1))
    for pair,reasons in groups.items():
        parents = tuple(dict.fromkeys((context,*pair,*(by_id[x].row for x in pair))))
        uid = "pair-"+digest([STAMP,parents])
        old = history.read(uid)
        if old is None:
            yield Record(uid,uid,now,("self",),"derived",canonical(["comparison",context,pair]),
                         tuple(reasons),based_on=parents,speaker=STAMP)


def licensed(history,context,uid,now,field,source):
    """Translate an explicit external suggestion into a defeasible experimental prior."""
    problem,at = fieldwork(history,context)
    report = history.available(source,at)
    if (field not in problem.fields or report is None or report.kind!="report"
            or report.speaker==STAMP):
        raise ValueError("an independent report and an observable field required")
    return Record(uid,uid,now,("self",),"derived",canonical(["prior",context,field]),
                  (Support(key(context,field),at,at+1),),based_on=(context,source),speaker=STAMP)


def selected(history,context,field,targets,known=None):
    spec,at = fieldwork(history,context,known)
    samples = measurements(history,context,known)
    checked = check(spec,field,samples)
    status = history.ask(key(context,field),at,known=known)
    usable = status.accepted() and checked.state not in ("counterexample","unfinished")
    if not 0<len(targets)<=64 or len(set(targets))!=len(targets):
        raise ValueError("unique target observations required")
    results = []
    for uid in targets:
        values = row(history,context,at,uid,known)
        results.append(forecast(spec,field,samples,values) if usable else
                       dict(ok=None,status="suspended",receipts=()))
    return dict(field=field,status=status.status,check=asdict(checked),usable=usable,results=results)
