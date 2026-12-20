"""Offline causal-consumer probe. Does not mark an adapter receipt as semantic use."""
from dataclasses import dataclass

from shadow import project


@dataclass(frozen=True)
class Result:
    state: object
    # Exact versioned input roots consumed by this deterministic computation.
    consumed: tuple[tuple[str,int],...]


def consumer_view(decision, authorized, live, enabled):
    return project(decision, authorized, live) if enabled else []


def reconcile(prior, view):
    """Toy world-state reader: keep unresolved disagreement explicit."""
    state=dict(prior)
    claims={}
    cited={}
    for group in view:
        revisions=dict(group["roots"])
        for card in group["cards"]:
            body=card["body"]
            if not isinstance(body,dict) or set(body)!={"variable","value"}:
                continue
            var,value=body["variable"],body["value"]
            if not isinstance(var,str) or type(value) is not int:
                continue
            claims.setdefault(var,set()).add(value)
            cited.setdefault(var,set()).update((r,revisions[r]) for r in card["refs"])
    traces=set()
    for variable,values in claims.items():
        state[variable]=next(iter(values)) if len(values)==1 else tuple(sorted(values))
        traces.update(cited[variable])
    return Result(state,tuple(sorted(traces)))


def recall_links(prior, view):
    """Different reader: a source index; it does not receive the reconciler's state."""
    links={k:tuple(v) for k,v in prior.items()}
    traces=set()
    for group in view:
        revisions=dict(group["roots"])
        for card in group["cards"]:
            body=card["body"]
            if not isinstance(body,dict) or set(body)!={"variable","value"}:
                continue
            var=body["variable"]
            if not isinstance(var,str):
                continue
            cites={(r,revisions[r]) for r in card["refs"]}
            links[var]=tuple(sorted(set(links.get(var,()))|cites))
            traces.update(cites)
    return Result(links,tuple(sorted(traces)))


def compare(consumer, baseline, decision, authorized, live):
    """Paired shadow run; a missing or irrelevant input is not counted as use."""
    off=consumer(baseline,consumer_view(decision,authorized,live,False))
    on=consumer(baseline,consumer_view(decision,authorized,live,True))
    return off,on,on.state!=off.state and bool(on.consumed)
