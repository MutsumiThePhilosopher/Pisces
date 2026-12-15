"""Research on the same Session used for vision, motor commands and corrections.

The language model can send a *suggestion* for a precisely bound question.
Only comparisons of external receipts can provide empirical support. The
original prompt is reconstructed from its dependencies, not an answer cache.
"""
from copy import copy
from dataclasses import asdict,dataclass,replace
import json

from . import concepts,conjecture,induction,theory
from .basis import Record,name
from .conjecture import canonical
from .world_loop import Condition,QueryBasis


def evidence(history,context):
    spec,at = theory.fieldwork(history,context)
    records = theory.measurements(history,context)
    return spec,at,records,[(v.values,v.ok) for v in records],list(dict.fromkeys(
        [context,*[x for r in records for x in (r.row,r.uid)]]))


def proposal(history,uid):
    event = history.read(name(uid))
    if event is not None and event.speaker==theory.STAMP and json.loads(event.content)[0]=="tested":
        context,field,source = theory.data(event,"tested")
        _,at = theory.fieldwork(history,context)
        if history.available(uid,at) is None or not applicable(history,context,field):
            raise ValueError("independent support unavailable")
        return context,field,"已有不同观察的相符回执","只在当前条件内有经验支持"
    context,field,reason,limit,model,request,base = theory.data(event,"proposal")
    spec,at = theory.fieldwork(history,context)
    if history.available(uid,at) is None or not field:
        raise ValueError("missing, withdrawn or invalid theory")
    if base is not None:
        parent,attr,*_ = proposal(history,base)
        if (context==parent or not applicable(history,parent,attr)):
            raise ValueError("source no longer supports this analogy")
    return context,field,reason,limit


def applicable(history,context,field):
    spec,at = theory.fieldwork(history,context)
    rows = theory.measurements(history,context)
    return (theory.check(spec,field,rows).state=="consistent_here"
            and history.ask(theory.key(context,field),at).accepted())


def independent(history,uid,now,original):
    """Recheck the formal portion only. An explanation's prose is *not* certified.

    The proposing event is part of discovery provenance. The new, narrow
    empirical result has its own local grounds. Withdrawing the initial
    suggestion does not undo the experiments. Comparisons remain revisable.
    """
    context,field,_,_ = proposal(history,original)
    if not applicable(history,context,field):
        raise ValueError("a proposal alone cannot earn independent support")
    return Record(uid,uid,now,("self",),"derived",canonical(["tested",context,field,original]),
                  based_on=(context,),speaker=theory.STAMP)


def enumerate_local(history,context,uid,now,limit):
    """Strong non-neural control. Exhaust every field with one global pair budget.

    Commit a local description only if exactly one property has any matched
    support without opposing evidence. It is not a uniquely identified cause.
    """
    problem,at = theory.fieldwork(history,context)
    if type(limit)!=int or not 0<=limit<=65536:
        raise ValueError("bounded total budget required")
    samples = theory.measurements(history,context)
    seen = []
    cost = 0
    for col in problem.fields:
        result = theory.check(problem,col,samples,limit-cost)
        cost += result.tested
        if result.tested!=result.total:
            return dict(status="unfinished",comparisons=cost),None
        if result.state=="consistent_here" and history.ask(theory.key(context,col),at).accepted():
            seen.append(col)
    if len(seen)!=1:
        return dict(status="ambiguous" if seen else "unresolved",comparisons=cost,possible=seen),None
    event = Record(uid,uid,now,("self",),"derived",canonical(["tested",context,seen[0],None]),
                   based_on=(context,),speaker=theory.STAMP)
    return dict(status="one_supported",comparisons=cost,field=seen[0]),event


def prepare(history,context,*,note=None,retry=(),retrieve=None,bridge=None):
    problem,at,rows,items,parents = evidence(history,context)
    message,related,method = "","","model"
    if note is not None:
        event = history.available(name(note),at)
        if event is None or event.kind!="report":
            raise ValueError("need a visible claim")
        parents.append(note)
        message = event.content
    if bridge is not None and retrieve is not None:
        raise ValueError("one source at a time")
    old = retrieve
    if bridge is not None:
        old,field,reason,limit = proposal(history,bridge)
        if not applicable(history,old,field):
            raise ValueError("no tested property to map")
    if old is not None:
        if old==context:
            raise ValueError("requires a different context")
        spec,_,_,data,refs = evidence(history,old)
        related = spec.show(data)
        parents.extend(refs)
        method = "retrieve"
        if bridge is not None:
            parents.append(bridge)
            related += "\n经这些操作暂时支持的字段、理由与待查限制："+canonical([field,reason,limit])
            method = "bridge"
    feedback = []
    ids = [r.uid for r in rows]
    if len(retry)>4 or len(set(retry))!=len(retry):
        raise ValueError("bounded re-examination required")
    for uid in retry:
        owner,field,_,_ = proposal(history,uid)
        if owner!=context:
            raise ValueError("challenge in a different study")
        result = theory.check(problem,field,rows)
        if not result.contradictions:
            raise ValueError("no empirical counterexample")
        first,last = result.contradictions[0]
        feedback.append((field,ids.index(first),ids.index(last)))
        parents.append(uid)
    text = conjecture.prompt(problem,items,note=message,related=related,method=method,feedback=feedback)
    parents = tuple(dict.fromkeys(parents))
    if len(parents)>64:
        raise ValueError("work set too large")
    # Bind to the actual versions as well as text. A later identical-looking
    # report must not silently inherit a previous source's proposal.
    packet = dict(text=text,parents=parents,method=method,
                  dependencies=conjecture.digest([asdict(history.read(uid)) for uid in parents]))
    return dict(packet,ticket=conjecture.digest(packet))


def submit(history,context,uid,now,options,ticket,model,text):
    packet = prepare(history,context,**options)
    if packet["ticket"]!=ticket:
        raise ValueError("stale language result")
    if type(text)!=str or len(text)>900:
        raise ValueError("bounded model output required")
    spec,at = theory.fieldwork(history,context)
    parsed = conjecture.parse(spec,text)
    values = parsed or ("","","")
    # A derivation with no Support is incapable of confirming its own theory.
    body = canonical(["proposal",context,*values,name(model),ticket,options.get("bridge")])
    return Record(uid,uid,now,("self",),"derived",body,based_on=packet["parents"],speaker=theory.STAMP)


def choose(history,context,uid,targets):
    """All choices here remain proposals. The actor must still dispatch and observe."""
    event = history.read(name(uid))
    if event is None or event.speaker!=theory.STAMP:
        raise ValueError("need a scoped suggestion")
    tag = json.loads(event.content)[0]
    spec,at = theory.fieldwork(history,context)
    if tag=="prior":
        scope,col = theory.data(history.available(uid,at),"prior")
    else:
        scope,col,_,_ = proposal(history,uid)
    if scope!=context:
        raise ValueError("incompatible theory")
    result = theory.selected(history,context,col,targets)
    answers = [r["ok"] for r in result["results"]]
    ready = [i for i,y in enumerate(answers) if y is True]
    return dict(result,choice=ready[0] if ready else None,scope=context,version=history.version,
                theory=uid,targets=targets)


@dataclass(frozen=True)
class Selection(QueryBasis):
    context: str
    proposal: str
    targets: tuple[str,...]
    selected: int

    def changed(self,old,current):
        if super().changed(old,current):
            return True
        try:
            earlier = choose(old,self.context,self.proposal,self.targets)
            updated = choose(current,self.context,self.proposal,self.targets)
        except ValueError:
            return True
        return (earlier["results"]!=updated["results"] or updated["choice"]!=self.selected)


def protect(loop,ticket,context,uid,targets):
    """Tie an existing action plan to the scope, evidence and theory it consulted."""
    plan = loop.check(ticket)
    if plan.query is not None or len(targets)!=len(plan.predictions):
        raise ValueError("one row per actual candidate and no prior goal required")
    result = choose(loop.history,context,uid,targets)
    if result["choice"] is None:
        loop.cancel(ticket)
        return result
    spec,at,rows,_,_ = evidence(loop.history,context)
    keys = {r.uid:r.row for r in rows}
    used = [k for r in result["results"] for k in r["receipts"]]
    watched = tuple(dict.fromkeys([context,uid,*targets,*used,*(keys[k] for k in used)]))
    conditions = [Condition(theory.key(context,result["field"]),at)]
    source = loop.history.read(uid)
    while source and json.loads(source.content)[0]=="proposal":
        parent = theory.data(source,"proposal")[-1]
        if parent is None:
            break
        older,attribute,*_ = proposal(loop.history,parent)
        _,before = theory.fieldwork(loop.history,older)
        conditions.append(Condition(theory.key(older,attribute),before))
        source = loop.history.read(parent)
    if len(watched)>64 or len(conditions)>16:
        raise ValueError("narrow the active set")
    loop.pending = replace(plan,query=Selection(at,watched,tuple(conditions),context,uid,
                                              tuple(targets),result["choice"]))
    return result


def commit_trial(loop,event,context):
    """Stage a receipt and *all* of its warranted comparisons before publication."""
    pending = copy(loop)
    pending.commit(event)
    for item in theory.findings(pending.history,context,event.happened):
        pending.commit(item)
    loop.__dict__.update(pending.__dict__)
    return loop.status()


def offerings(history,targets):
    """The application exposes only permitted observations. It cannot set a hypothesis."""
    if (type(targets) not in (list,tuple) or not 1<=len(targets)<=24
            or len(set(targets))!=len(targets)):
        raise ValueError("bounded distinct observations required")
    context = theory.data(history.read(name(targets[0])),"row")[0]
    problem,at,rows,examples,refs = evidence(history,context)
    options = [theory.row(history,context,at,t) for t in targets]
    if set(targets).intersection(r.row for r in rows):
        raise ValueError("experiment already attempted")
    return context,problem,at,examples,options,list(dict.fromkeys(refs+list(targets)))


def inquiry(history,targets,previous=None,syntax="infix"):
    context,problem,at,known,options,refs = offerings(history,targets)
    if len({v for x,v in known})<2:
        return dict(status="insufficient_variation")
    feedback = ""
    if previous is not None:
        old = history.available(name(previous),at)
        prior,packet = theory.data(old,"expressions")
        if prior!=context or tuple(packet["targets"])!=tuple(targets) or packet["admissible"]:
            raise ValueError("no such unresolved suggestion")
        feedback = canonical([packet["text"],packet["message"]])
        refs.append(previous)
    if len(refs)>64:
        raise ValueError("reduce the work set")
    text = concepts.problem_text(problem,known,options,feedback,syntax=syntax)
    fingerprint = conjecture.digest([asdict(history.read(k)) for k in refs])
    ticket = conjecture.digest([theory.STAMP,text,fingerprint])
    return dict(status="open",ticket=ticket,context=context,text=text,parents=refs)


def suggest(history,uid,now,targets,previous,ticket,model,text,syntax="infix"):
    offer = inquiry(history,targets,previous,syntax)
    if offer["status"]!="open" or offer["ticket"]!=ticket:
        raise ValueError("expired inquiry")
    if type(text)!=str or len(text.encode())>3072:
        raise ValueError("bounded language proposal required")
    context,problem,at,known,options,_ = offerings(history,targets)
    checked = concepts.critique(problem,known,options,text,syntax)
    record = dict(ticket=ticket,model=name(model),targets=targets,text=text,previous=previous,
                  message=checked["message"],admissible=checked["admissible"],syntax=syntax)
    # This saves the language input and its dependencies, never a new world fact.
    return Record(uid,uid,now,("self",),"derived",canonical(["expressions",context,record]),
                  based_on=tuple(offer["parents"]),speaker=theory.STAMP),checked


def definitions(history,uid):
    record = history.read(name(uid))
    context,packet = theory.data(record,"expressions")
    problem,at = theory.fieldwork(history,context)
    if not packet["admissible"] or history.available(uid,at) is None:
        raise ValueError("unreviewed or expired definitions")
    past = theory.measurements(history,context,history.positions[uid])
    known = [(t.values,t.ok) for t in past]
    options = [theory.row(history,context,at,t) for t in packet["targets"]]
    hypotheses,which = concepts.parse(problem,known,options,packet["text"],packet["syntax"])
    return context,packet,problem,at,hypotheses,which


def consequences(history,uid,targets,experiment=False):
    """Check current evidence against *both* saved predictions, including adverse results."""
    event = history.read(name(uid))
    if event is not None and event.speaker==theory.STAMP and json.loads(event.content)[0]=="search":
        return after_search(history,uid,targets,experiment)
    context,packet,problem,at,hypotheses,which = definitions(history,uid)
    if not 1<=len(targets)<=24 or len(set(targets))!=len(targets):
        raise ValueError("distinct visible alternatives required")
    rows = theory.measurements(history,context)
    claimed = [theory.row(history,context,at,k) for k in targets]
    errors = [[t.uid for t in rows if h.result(problem,t.values)!=t.ok] for h in hypotheses]
    active = [i for i,why in enumerate(errors) if not why]
    forecasts = [[h.result(problem,x) for x in claimed] for h in hypotheses]
    # The comparison starts only after the model has committed its predictions.
    tests = [t.uid for t in rows if history.positions[t.uid]>history.positions[uid]
             and hypotheses[0].result(problem,t.values)!=hypotheses[1].result(problem,t.values)]
    if experiment:
        if (tuple(targets)!=tuple(packet["targets"]) or len(active)!=2
                or packet["ticket"]!=inquiry(history,targets,packet["previous"],packet["syntax"]).get("ticket")):
            raise ValueError("world changed before the experiment")
        choice = which
    else:
        # No direct use of a mere proposal. A new distinguishing observation
        # must have arrived and the remaining rule must predict success.
        choices = [i for i in range(len(targets)) if active and tests
                   and all(forecasts[j][i] for j in active)]
        choice = choices[0] if choices else None
    return dict(choice=choice,forecasts=forecasts,errors=errors,active=active,
                concepts=[h.concept for h in hypotheses],tests=tests,
                targets=list(targets),source=uid,context=context,experiment=experiment)


@dataclass(frozen=True)
class Experiment(QueryBasis):
    proposal: str
    targets: tuple[str,...]
    selected: int
    test: bool

    def changed(self,old,current):
        if super().changed(old,current):
            return True
        try:
            return (consequences(old,self.proposal,self.targets,self.test)!=
                    consequences(current,self.proposal,self.targets,self.test))
        except ValueError:
            return True


def bind_experiment(loop,ticket,uid,targets,test):
    plan = loop.check(ticket)
    if (type(test)!=bool or plan.query is not None or plan.alternatives is not None
            or len(targets)!=len(plan.predictions)):
        raise ValueError("unbound actions in the same environment required")
    result = consequences(loop.history,uid,targets,test)
    if result["choice"] is None:
        loop.cancel(ticket)
        return result
    _,at = theory.fieldwork(loop.history,result["context"])
    watched = tuple(dict.fromkeys([uid,*targets,*result["tests"]]))
    loop.pending = replace(plan,query=Experiment(at,watched,(),uid,tuple(targets),result["choice"],test))
    return result


@dataclass(frozen=True)
class Paired:
    """A declared mapping from one actual click to an observable result.

    Bind it before release. A reporting failure is not a negative observation.
    """
    query: object
    context: str
    subject: str
    at: int
    selected: int
    paired: bool = True

    def changed(self,old,current):
        return (current.available(self.context,self.at) is None
                or current.available(self.subject,self.at) is None
                or self.query is not None and self.query.changed(old,current))


def pair(loop,ticket,context,targets):
    item = loop.check(ticket)
    query = item.query
    _,at = theory.fieldwork(loop.history,context)
    if (type(targets) not in (list,tuple) or len(targets)!=len(item.predictions)
            or not targets or len(set(targets))!=len(targets) or item.alternatives is not None):
        raise ValueError("need the current visible alternatives in action order")
    if query is None:
        if len(targets)!=1:
            raise ValueError("only a single prescribed observation can omit a selection")
        index = 0
    else:
        from .exchange_session import Applied
        from .reconcile import Decision
        if not isinstance(query,(Selection,Experiment,Applied,Decision)) or query.targets!=tuple(targets):
            raise ValueError("different selection or order")
        index = query.selected
    for target in targets:
        theory.row(loop.history,context,at,target)
    binding = Paired(query,context,targets[index],at,index)
    loop.pending = replace(item,query=binding)
    return dict(ticket=ticket,context=context,subject=binding.subject,index=index)


def paired_receipt(loop,ticket,motor,field,reading,mask,elapsed,now,ok):
    """Commit both views of one action or neither. Rereading it cannot add a source.

    A receipt can arrive after a retraction. Preserve its historical occurrence
    and its actual provenance even when the old observation is out of scope.
    """
    p = loop.check(ticket,released=True)
    link = p.query
    if not isinstance(link,Paired) or p.release!=link.selected:
        raise ValueError("no such measurement in flight")
    if ok is not None and type(ok)!=bool:
        raise ValueError("expected observed success, failure or missing result")
    stage = copy(loop)
    actual = stage.receive(ticket,motor,field,reading,mask,elapsed,paired=True)
    key = "observed-"+ticket
    parents = ("physical:"+ticket,link.context,link.subject)
    event = Record(key,key,now,("self",),"derived",
                   canonical(["trial" if ok is not None else "missing",link.context,link.subject,ok]),
                   based_on=parents,speaker=theory.STAMP)
    stage.commit(event)
    eligible = stage.history.available(key,link.at) is not None and ok is not None
    if eligible:
        for finding in theory.findings(stage.history,link.context,now):
            stage.commit(finding)
    loop.__dict__.update(stage.__dict__)
    return dict(**loop.status(),observed=key,subject=link.subject,eligible=eligible,
                score=actual["score"],attributed=actual["attributed"],revision_nats=actual["revision_nats"])


def search(history,uid,now,targets,price,reader):
    context,spec,at,known,options,refs = offerings(history,targets)
    packet = induction.document(spec,known,options,reader,price)
    if packet["status"]!="ranked":
        return None,packet
    body = dict(question=packet["question"],model=packet["model"],weights=packet["weights"],
                scores=packet["scores"],targets=targets,price=price,rulebook=conjecture.digest(
                    [packet["concepts"],packet["forecasts"]]),observations=len(known))
    event = Record(uid,uid,now,("self",),"derived",canonical(["search",context,body]),
                   based_on=tuple(refs),speaker=theory.STAMP)
    return event,packet


def after_search(history,uid,targets,test):
    context,packet = theory.data(history.read(uid),"search")
    spec,at = theory.fieldwork(history,context)
    if history.available(uid,at) is None or not 1<=len(targets)<=24 or len(set(targets))!=len(targets):
        raise ValueError("invalid comparison or unavailable grounding")
    former = theory.measurements(history,context,history.positions[uid])
    initial = [theory.row(history,context,at,t) for t in packet["targets"]]
    batch = induction.synthesize(spec,[(x.values,x.ok) for x in former],initial)
    captions = [h.concept for h in batch.hypotheses]
    if (packet["rulebook"]!=conjecture.digest([captions,batch.forecasts])
            or len(former)!=packet["observations"]):
        raise ValueError("new synthesis rules require explicit migration")
    views = [theory.row(history,context,at,k) for k in targets]
    rows = theory.measurements(history,context)
    values = induction.assess(batch.hypotheses,rows,views,spec,packet["weights"])
    fresh = [r.uid for r in rows if history.positions[r.uid]>history.positions[uid]
             and len({h.result(spec,r.values) for h in batch.hypotheses})>1]
    if test:
        if list(targets)!=packet["targets"] or rows!=former:
            raise ValueError("experiment context changed")
        choice = induction.experiment(batch.forecasts,packet["weights"],packet["price"])["choice"]
    else:
        # A reversible local trial can use tentative forecasts. A proposal
        # alone cannot authorize external effects or override access control.
        scores = values["success"]
        choice = max(range(len(scores)),key=scores.__getitem__) if scores and max(scores)>0 else None
    return dict(**values,choice=choice,tests=fresh,targets=list(targets),source=uid,
                context=context,concepts=captions,experiment=test)


def dispatch(loop,request,reader=None):
    history = loop.history
    match request:
        case ["pair",ticket,context,targets]:
            return pair(loop,ticket,context,targets)
        case ["search",uid,now,targets,price,mode]:
            if mode not in ("uniform","semantic") or (mode=="semantic" and reader is None):
                raise ValueError("unavailable proposal prior")
            event,report = search(history,uid,now,targets,price,reader if mode=="semantic" else None)
            if event is not None:
                loop.commit(event)
            return report
        case ["inquire",targets,previous]:
            return inquiry(history,targets,previous)
        case ["suggest",uid,now,targets,previous,ticket,model,text]:
            event,report = suggest(history,uid,now,targets,previous,ticket,model,text)
            state = loop.commit(event)
            return dict(check=report,version=state["version"])
        case ["explain",uid,targets]:
            return consequences(history,uid,targets)
        case ["experiment",ticket,uid,targets,test]:
            return bind_experiment(loop,ticket,uid,targets,test)
        case ["scope",uid,now,at,scope,act,fields]:
            item = theory.declaration(uid,now,conjecture.Problem(scope,act,tuple(fields)),at)
        case ["row",context,uid,now,values,audience]:
            item = theory.observe(history,context,uid,now,values,tuple(audience))
        case ["result",context,uid,now,subject,ok,origin]:
            return commit_trial(loop,theory.receipt(history,context,uid,now,subject,ok,origin),context)
        case ["prior",context,uid,now,field,source]:
            item = theory.licensed(history,context,uid,now,field,source)
        case ["review",context,limit,known]:
            return [asdict(r) for r in theory.review(history,context,limit,known)]
        case ["prepare",context,options]:
            return prepare(history,context,**options)
        case ["submit",context,uid,now,options,ticket,model,text]:
            item = submit(history,context,uid,now,options,ticket,model,text)
        case ["test",uid,now,source]:
            item = independent(history,uid,now,source)
        case ["enumerate",context,uid,now,limit]:
            outcome,event = enumerate_local(history,context,uid,now,limit)
            if event is not None:
                loop.commit(event)
            return outcome
        case ["choose",context,uid,targets]:
            return choose(history,context,uid,targets)
        case ["protect",ticket,context,uid,targets]:
            return protect(loop,ticket,context,uid,targets)
        case _:
            raise ValueError("unknown research operation")
    return loop.commit(item)
