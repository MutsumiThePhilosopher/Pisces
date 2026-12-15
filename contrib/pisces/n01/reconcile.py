"""Test neural expectations against explicit hypotheses on the same receipts.

This path may revisit the evidence. It is not a strict latent-only test.
The grounding hypothesis is explicit: a common operation across a series
of isolated windows, exact correspondence by reference, stable policy and
a single confirmed anchor in each window. Failure can call any of these
assumptions into question. No domain labels occur in this process.
"""
from copy import copy
from dataclasses import dataclass,replace
import json
import math

from . import observed_change as change,theory
from .basis import Record,name,timepoint
from .conjecture import canonical,digest
from .exchange_session import display
from .world_loop import QueryBasis,fingerprint


def bind(history,windows,targets,known=None):
    """Bind every observation in each declared context, in observed order."""
    if (type(windows) not in (list,tuple) or not 2<=len(windows)<=6
            or any(type(w) not in (list,tuple) or len(w)!=2 for w in windows)
            or len({name(w[0]) for w in windows})!=len(windows)
            or type(targets) not in (list,tuple) or not 1<=len(targets)<=12
            or len(set(targets))!=len(targets)):
        raise ValueError("need ordered, distinct windows and visible objects")
    present,initial = windows[-1]
    spec,at = theory.fieldwork(history,present,known)
    identities,parents,examples = set(),[],[]
    last = -1
    for context,key in windows:
        other,when = theory.fieldwork(history,context,known)
        if (other.action!=spec.action or set(other.fields)!=set(spec.fields)
                or history.positions[context]<=last or when>at):
            raise ValueError("no verified correspondence or incorrect order")
        last = history.positions[context]
        index = [other.fields.index(k) for k in spec.fields]
        def align(values):
            return tuple(values[i] for i in index)
        receipts = theory.measurements(history,context,known)
        if not receipts or receipts[0].uid!=key or not receipts[0].ok:
            raise ValueError("need the current confirmed anchor")
        anchor = align(receipts[0].values)
        parents.append(context)
        for i,t in enumerate(receipts):
            if t.origin in identities:
                raise ValueError("duplicate supporting experience")
            identities.add(t.origin)
            parents.extend([t.uid,t.row])
            if i:
                delta = change.contrasts(anchor,align(t.values))
                examples.append(change.Sample(t.uid,delta,t.ok))
    options = [change.contrasts(anchor,theory.row(history,present,at,name(k),known)) for k in targets]
    deps = tuple(dict.fromkeys(parents+list(targets)))
    if len(deps)>63 or any(history.available(k,at,known=known) is None for k in deps):
        raise ValueError("reduce scope or recheck withdrawn grounds")
    return spec,at,examples,options,deps


def audit(history,event):
    """Reproduce the pre-action version without seeing a later receipt."""
    current,packet = theory.data(event,"outlook")
    windows,targets = packet["windows"],packet["targets"]
    if current!=windows[-1][0]:
        raise ValueError("unbound outlook")
    past = history.positions[event.uid]
    spec,at,examples,options,deps = bind(history,windows,targets,past)
    if (deps+(packet["source"],)!=event.based_on or packet["before"]!=past
            or packet["checker"]!=change.REVISION):
        raise ValueError("incompatible binding or checker")
    result = change.evaluate(spec,examples,options,packet["estimate"]["success"],packet["price"])
    if digest(result)!=packet["predictions"]:
        raise ValueError("incompatible prediction rules")
    return packet,result,at


def follow(history,uid):
    """One issue with provenance and an immutable earlier forecast, even after retraction."""
    event = history.read(name(uid))
    packet,before,at = audit(history,event)
    windows,targets = packet["windows"],packet["targets"]
    common = dict(uid=uid,time=event.happened,version=packet["before"],adapter=packet["adapter"],
                  context=windows[-1][0],targets=targets,chosen=packet["selected"],
                  past=before,age=history.version-history.positions[uid]-1)
    if history.available(uid,at) is None:
        return dict(common,status="withdrawn",after=None)
    spec,_,observations,options,_ = bind(history,windows,targets)
    now = change.evaluate(spec,observations,options,before["neural"],packet["price"])
    tests = []
    for t in theory.measurements(history,windows[-1][0]):
        if t.row not in targets or history.positions[t.uid]<=history.positions[uid]:
            continue
        i = targets.index(t.row)
        p = before["neural"][i]
        failed = [law["id"] for law,row in zip(before.get("models",()),before.get("forecasts",()))
                  if row[i]!=t.ok]
        tests.append(dict(receipt=t.uid,row=t.row,actual=t.ok,eliminated=failed,
                          neural_error=(p-t.ok)**2,neural_miss=(p>.5)!=t.ok,
                          explicit_error=(before["explicit"][i]-t.ok)**2 if "explicit" in before else None))
    state = now["status"]
    if state=="supported_here":
        if now["opposed"]:
            state = "neural_lag"
        elif tests:
            state = "tested_here"
    return dict(common,status=state,tests=tests,after=now)


def agenda(history,limit):
    """A short queue over recent inquiries. Report the unchecked tail explicitly."""
    if type(limit)!=int or not 1<=limit<=32:
        raise ValueError("bounded review required")
    candidates = [e for e in reversed(history.events) if e.speaker==theory.STAMP
                  and json.loads(e.content)[0]=="outlook"]
    items = []
    for event in candidates[:limit]:
        row = follow(history,event.uid)
        latest = row["after"] or row["past"]
        affected = len(latest.get("disputed",()))+len(latest.get("opposed",()))
        status = row["status"]
        if status in ("withdrawn","tested_here","supported_here"):
            continue
        items.append(dict(uid=event.uid,status=status,affected=affected,age=row["age"],
                          context=row["context"],priority=affected+min(row["age"]/32,1)))
    return dict(issues=sorted(items,key=lambda i:-i["priority"]),total=len(candidates),
                unchecked=max(len(candidates)-limit,0))


@dataclass(frozen=True)
class Decision(QueryBasis):
    needs_binding = True
    uid: str
    targets: tuple
    selected: int
    windows: tuple
    dependencies: tuple

    def changed(self,old,current):
        if super().changed(old,current):
            return True
        try:
            return bind(current,self.windows,self.targets)[-1]!=self.dependencies
        except ValueError:
            return True


def weigh(loop,workspace,reader,ticket,uid,now,source,windows,targets,style,mode,price):
    """Register the incompatible forecasts BEFORE any choice can be sent."""
    history = loop.history
    plan = loop.check(ticket)
    if (mode not in ("investigate","choice") or type(style)!=int or style not in (0,1)
            or workspace is None or plan.query is not None or plan.alternatives is not None
            or history.read(name(uid)) is not None):
        raise ValueError("a new question and an uncommitted plan required")
    spec,at,examples,options,refs = bind(history,windows,targets)
    ground = workspace.live.get(name(source))
    if (not hasattr(reader,"predict") or ground is None or ground.latent.revision!=reader.version
            or fingerprint(ground.latent.state)!=ground.stamp or len(targets)!=len(plan.predictions)
            or (ground.context,ground.initial)!=tuple(windows[0])
            or history.positions[windows[1][0]]<ground.version):
        raise ValueError("no compatible memory for this choice")
    ground.check(history)
    context,first = windows[-1]
    if set(targets).intersection(t.row for t in theory.measurements(history,context)):
        raise ValueError("one new decision per offer")
    view,_,_ = display(history,context,first,targets)
    estimate = reader.predict(ground.latent,view,style,"latent")
    if any(p is not None and (len(p)!=len(targets) or not all(math.isfinite(x) and 0<=x<=1 for x in p))
           for p in estimate.values()):
        raise ValueError("incomplete neural prediction")
    report = change.evaluate(spec,examples,options,estimate["success"],price)
    selected = report[mode]
    packet = dict(source=source,adapter=reader.version,windows=windows,targets=targets,
                  estimate=estimate,before=history.version,checker=change.REVISION,
                  style=style,mode=mode,price=price,selected=selected,predictions=digest(report),
                  correspondence="reference-equality",scope="stable-within-linked-observations")
    entry = Record(uid,uid,timepoint(now),("self",),"derived",canonical(["outlook",context,packet]),
                   based_on=refs+(source,),speaker=theory.STAMP)
    stage = copy(loop)
    stage.commit(entry)
    if stage.history.available(uid,at) is None:
        raise ValueError("forecast derived from retired evidence")
    if selected is None:
        stage.cancel(ticket)
    else:
        query = Decision(at,(uid,),(),uid,tuple(targets),selected,tuple(map(tuple,windows)),refs)
        stage.pending = replace(stage.check(ticket),query=query)
    loop.__dict__.update(stage.__dict__)
    return dict(uid=uid,version=history.version,estimate=estimate,report=report,mode=mode,
                selected=selected,adapter=reader.version,targets=targets)
