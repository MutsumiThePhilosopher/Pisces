"""Address a past experience as a goal, without seeing its old image again.

What is sought may change after a linguistic correction. This layer reads
the *same* sealed event distribution, never calls the observation encoder
or the transition network and never integrates the statement as a receipt.
"""
from dataclasses import replace
import json
import math

import torch

from . import decision,interpretation,recall
from .basis import name
from .world_loop import Condition,QueryBasis


def retained(loop):
    """Return only references actually represented in the current state."""
    if loop.current is None or loop.stale or not isinstance(loop.net,recall.World):
        return ()
    effects = loop.current.effects
    if effects is None:
        return ()
    # The log includes everything that happened. The suffix additionally
    # distinguishes observed events from accepted attributions.
    keys = [e.uid for e in loop.history.events if e.kind=="receipt" and e.uid.startswith("physical:")]
    n = len(loop.attributions)
    if len(keys)!=loop.received or n>len(keys):
        raise ValueError("broken action history")
    used = [True]*(len(keys)-n)+[credit for _,credit in loop.attributions]
    eligible = tuple(k for k,take in zip(keys,used,strict=True) if take)[-loop.net.limit:]
    if len(eligible)!=effects.size(1):
        raise ValueError("untraceable contents")
    return eligible


def component_mass(pred,n,branches):
    """Project a forecast to recurrent and historical causes. No factor is recopied."""
    z = pred.log_prior
    if z.size(0)!=1:
        raise ValueError("one owner per forecast")
    if z.size(1)==(n+1)*branches:
        parts = z[0].unflatten(0,(n+1,branches)).logsumexp(1)
    elif z.size(1)==n+branches:
        parts = torch.cat([z[0,:branches].logsumexp(0,keepdim=True),z[0,branches:]])
    else:
        raise ValueError("forecast does not match the memory")
    return parts.log_softmax(0)


def links(history,scope,labels):
    """A real annotation must refer to an already received physical event."""
    if len(labels)!=len(scope.names) or len(set(labels))!=len(labels):
        raise ValueError("need a distinct annotation for each alternative")
    rows = {}
    for uid in labels:
        e = history.available(name(uid),scope.at)
        if e is None or e.kind not in ("observation","receipt"):
            raise ValueError("no valid observation of this association")
        raw = json.loads(e.content)
        if not isinstance(raw,dict) or set(raw)!={"subject","receipt"}:
            raise ValueError("expected a subject and the receipt it was observed with")
        key,receipt = name(raw["subject"]),name(raw["receipt"])
        actual = history.read(receipt)
        if (key in rows or actual is None or not receipt.startswith("physical:")
                or actual.kind!="receipt" or history.positions[receipt]>=history.positions[uid]):
            raise ValueError("unknown, repeated or later observation")
        rows[key] = receipt
    if set(rows)!=set(scope.names):
        raise ValueError("different observed inventory")
    return tuple(rows[q] for q in scope.names)


def identify(history,scope,reading):
    """Treat the inventory as locally exhaustive, never as a universal ontology."""
    states = tuple(history.ask(atom,scope.at).status for atom in scope.options)
    if any(v not in ("supported","opposed","unknown") for v in states):
        return None,"unresolved"
    supported = states.count("supported")
    if supported>1 or states.count("opposed")==len(states):
        return None,"inconsistent"
    if supported==1:
        return tuple(float(v=="supported") for v in states),"confirmed"
    raw = scope.base if reading is None else reading.weights(scope)
    active = [value if state=="unknown" else 0. for state,value in zip(states,raw)]
    if math.fsum(active)<=0:
        return None,"inconsistent"
    return tuple(v/math.fsum(active) for v in active),"tentative" if reading is not None else "prior"


@torch.inference_mode()
def locate(loop,ticket,inventory,labels,source,reader,cost,coverage):
    """Choose among existing motor forecasts by what an earlier effect meant.

    Log odds compare that effect with the recurrent alternative for the
    *same* candidate action. They rank the contacts. They are not empirical
    success probabilities. Raw branch mass is returned for comparison.
    """
    plan = loop.check(ticket)
    if plan.query is not None and type(plan.query) is not QueryBasis:
        raise ValueError("a different goal is already bound to this action")
    if plan.alternatives is not None:
        raise ValueError("a goal query needs the unconditioned physical predictions")
    history = loop.history
    register = history.read(name(inventory))
    if register is None or register.kind not in ("observation","receipt"):
        raise ValueError("missing inventory")
    scope = interpretation.Scope.parse(register.content)
    if history.available(inventory,scope.at) is None:
        raise ValueError("inventory withdrawn")
    reading = None
    if source is not None:
        _,reading = interpretation.restore(history,name(source),reader)
        if reading.inventory!=inventory or history.available(source,scope.at) is None:
            raise ValueError("withdrawn or incompatible question")
    if type(labels) not in (tuple,list) or not all(type(q)==str for q in labels):
        raise ValueError("annotation references required")
    ids = links(history,scope,labels)
    references = retained(loop)
    weights,status = identify(history,scope,reading)
    if weights is None or any(key not in references for key in ids):
        loop.cancel(ticket)
        return dict(status=status if weights is None else "outside_memory",selected=None)
    masses = torch.stack([component_mass(q,len(references),loop.net.c.branches)
                          for q in plan.predictions],1)
    rows = masses[[1+references.index(key) for key in ids]]
    odds = (rows-masses[:1]).tolist()
    prior = masses[0].exp().tolist()
    result = decision.inspect(ticket,odds,weights,cost,coverage,source,prior)
    result.update(status=status,mass=rows.exp().tolist(),references=ids)
    # The same pre-action projection may be queried more than once. Retain
    # dependencies of every consulted explanation until selection or cancellation.
    watched = (inventory,*labels,*((source,) if source is not None and status=="tentative" else ()))
    conditions = tuple(Condition(a,scope.at) for a in scope.options)
    if plan.query is not None:
        if plan.query.at!=scope.at:
            raise ValueError("do not conflate source validity at two world times")
        watched = tuple(dict.fromkeys(plan.query.records+watched))
        conditions = tuple(dict.fromkeys(plan.query.conditions+conditions))
    if len(watched)>64 or len(conditions)>64:
        raise ValueError("the consultation budget is exhausted")
    loop.pending = replace(plan,query=QueryBasis(scope.at,tuple(watched),conditions))
    return result
