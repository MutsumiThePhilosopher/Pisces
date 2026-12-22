"""H02 CPU-only hybrid dynamics. Values are estimates; not grants or facts.

No I/O, scheduler, model, clocks, RNG or journal access in the numerical core.
The existing owner is responsible for authenticating source references and
event order, and for selecting/committing authorized opportunities.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from math import exp, isfinite, ceil, sqrt

SCHEMA="pisces.dynamics/1"
MAX_NODES=64
MAX_EDGES=256
MAX_DT=86400.
MAX_FEEDBACK=256


def _unit(x):
    return type(x) in (float,int) and isfinite(x) and 0<=x<=1


def _optional(x):
    return x is None or _unit(x)


def _finite(x):
    return type(x) in (float,int) and isfinite(x)


def _clip(x):
    return max(0.,min(1.,x))


def relax(x,y,dt,tau):
    return y+(x-y)*exp(-dt/tau)


@dataclass(frozen=True)
class Profile:
    tau_load:float=120.
    tau_activation:float=600.
    tau_saturation:float=900.
    beta:float=.35
    max_step:float=30.
    min_value:float=.015
    repeat_rate:float=.25
    gain_rate:float=.5
    pulse:float=.30
    error_short_rate:float=.4
    error_long_rate:float=.1
    error_scale:float=1.
    load_weight:float=.25
    risk_weight:float=.30
    cost_weight:float=.15
    load_ceiling:float=.80
    preferred_load:float=.30
    def __post_init__(self):
        rates=(self.repeat_rate,self.gain_rate,self.pulse,self.error_short_rate,
               self.error_long_rate,self.load_weight,self.risk_weight,self.cost_weight,
               self.load_ceiling,self.preferred_load,self.min_value)
        taus=(self.tau_load,self.tau_activation,self.tau_saturation)
        if not (all(_unit(x) for x in rates) and 0<=self.beta<=.5 and
                all(_finite(x) and x>=1 for x in taus) and _finite(self.max_step)
                and 1<=self.max_step<=min(taus)/2 and _finite(self.error_scale)
                and self.error_scale>0 and self.error_short_rate>=self.error_long_rate
                and self.preferred_load<=self.load_ceiling):
            raise ValueError("dynamics_profile")


@dataclass(frozen=True)
class Node:
    id:str
    refs:tuple[str,...]
    base:float=0.
    activation:float=0.
    saturation:float=0.
    progress:float|None=None
    uncertainty:float|None=None
    information_value:float|None=None
    error_short:float|None=None
    error_long:float|None=None
    error_square_long:float|None=None
    samples:int=0
    target:str|None=None
    last_ref:str|None=None
    feedback_refs:tuple[str,...]=()
    prediction_refs:tuple[str,...]=()
    def __post_init__(self):
        if not (isinstance(self.id,str) and self.id and self.refs and len(self.refs)<=32
                and all(isinstance(r,str) and r for r in self.refs)
                and len(set(self.refs))==len(self.refs)
                and all(_unit(x) for x in (self.base,self.activation,self.saturation))
                and all(_optional(x) for x in (self.progress,self.uncertainty,
                    self.information_value,self.error_short,self.error_long,self.error_square_long))
                and type(self.samples) is int and 0<=self.samples<=2**53-1
                and (self.target is None or isinstance(self.target,str))
                and (not self.samples or self.target and None not in (self.error_short,self.error_long,self.error_square_long))
                and len(self.feedback_refs)<=16 and len(self.prediction_refs)<=16):
            raise ValueError("dynamics_node")


@dataclass(frozen=True)
class Edge:
    source:str
    target:str
    weight:float
    refs:tuple[str,...]
    def __post_init__(self):
        if not self.source or not self.target or not _unit(self.weight) or not self.refs:
            raise ValueError("dynamics_edge")


@dataclass(frozen=True)
class State:
    nodes:tuple[Node,...]=()
    load:float|None=None
    risk:float|None=None
    budget_risk:float|None=None
    disk_risk:float|None=None
    occupancy:float|None=None
    watermark:int=0
    elapsed:float=0.
    resource_ref:str|None=None
    def __post_init__(self):
        if not (len(self.nodes)<=MAX_NODES and all(isinstance(n,Node) for n in self.nodes)
                and len({n.id for n in self.nodes})==len(self.nodes)
                and all(_optional(x) for x in (self.load,self.risk,self.budget_risk,self.disk_risk,self.occupancy))
                and type(self.watermark) is int and 0<=self.watermark<=2**53-1
                and _finite(self.elapsed) and 0<=self.elapsed<=2**53-1):
            raise ValueError("dynamics_state")


@dataclass(frozen=True)
class Observation:
    seq:int
    ref:str
    node:str|None=None
    kind:str="unknown"
    gain:float|None=None
    error:float|None=None
    target:str|None=None
    occupancy:float|None=None
    risk:float|None=None
    uncertainty:float|None=None
    information_value:float|None=None
    def __post_init__(self):
        if not (type(self.seq) is int and 0<self.seq<2**53 and isinstance(self.ref,str) and self.ref
                and self.kind in ("gain","repeat","prediction","resource","unknown","evidence")
                and all(_optional(x) for x in (self.gain,self.error,self.occupancy,self.risk,
                    self.uncertainty,self.information_value))
                and (self.kind=="resource" or self.node)
                and (self.kind not in ("gain","repeat") or self.gain is not None)
                and (self.kind!="prediction" or self.target and self.error is not None)):
            raise ValueError("dynamics_observation")


@dataclass(frozen=True)
class Option:
    id:str
    node:str
    refs:tuple[str,...]
    cost:float|None=None
    kind:str="reflect"
    allowed:bool=True
    information_value:float|None=None
    regulation_delta:float|None=None
    def __post_init__(self):
        if not self.id or not self.node or not self.refs or not _optional(self.cost) or type(self.allowed) is not bool or not _optional(self.information_value) or (self.regulation_delta is not None and not (_finite(self.regulation_delta) and -1<=self.regulation_delta<=1)):
            raise ValueError("dynamics_option")


@dataclass(frozen=True)
class Score:
    id:str
    node:str
    value:float
    features:tuple[tuple[str,float],...]


def _incoming(nodes,edges):
    """At most one strongest relation from a source to a target; aliases do not stack."""
    if len(edges)>MAX_EDGES:
        raise ValueError("dynamics_edge_limit")
    known={n.id for n in nodes}
    strongest={}
    for e in edges:
        if e.source in known and e.target in known:
            pair=e.target,e.source
            strongest[pair]=max(strongest.get(pair,0.),e.weight)
    result={n.id:[] for n in nodes}
    for (i,j),w in sorted(strongest.items()):
        result[i].append((j,w))
    return {i:tuple((j,w/max(1.,sum(x[1] for x in group))) for j,w in group)
            for i,group in result.items()}


def advance(state:State,dt:float,edges=(),profile=Profile()):
    """Bounded synchronous relaxation, elapsed is active authorized seconds only."""
    if not _finite(dt) or not 0<=dt<=MAX_DT:
        raise ValueError("dynamics_elapsed")
    if not dt:
        return state
    incoming=_incoming(state.nodes,edges)
    steps=max(1,ceil(dt/profile.max_step))
    h=dt/steps
    nodes=state.nodes
    for _ in range(steps):
        a={n.id:n.activation for n in nodes}
        nodes=tuple(replace(n,activation=_clip(relax(n.activation,
                    _clip(n.base+profile.beta*sum(w*a[j] for j,w in incoming[n.id])),
                    h,profile.tau_activation))) for n in nodes)
    # Scalar load/saturation can be integrated analytically across the entire interval.
    nodes=tuple(replace(n,saturation=_clip(relax(n.saturation,0.,dt,profile.tau_saturation))) for n in nodes)
    load=state.load
    if load is not None and state.occupancy is not None:
        load=_clip(relax(load,state.occupancy,dt,profile.tau_load))
    return replace(state,nodes=nodes,load=load,elapsed=state.elapsed+dt)


def assimilate(state:State,events,profile=Profile()):
    """Events asserted by trusted owner; only new ordered sequence entries act."""
    if len(events)>MAX_FEEDBACK:
        raise ValueError("dynamics_feedback_limit")
    out=state
    for e in events:
        if e.seq<=out.watermark:
            continue
        if e.kind=="resource":
            out=replace(out,occupancy=e.occupancy,risk=e.risk,
                        load=(e.occupancy if out.load is None else out.load),resource_ref=e.ref,
                        watermark=e.seq)
            continue
        nodes=[]
        for n in out.nodes:
            if n.id!=e.node or e.kind=="unknown" or e.ref==n.last_ref:
                nodes.append(n);continue
            fields={"last_ref":e.ref}
            if e.kind=="repeat":
                fields["saturation"]=_clip(n.saturation+profile.repeat_rate*(1-e.gain)*(1-n.saturation))
            elif e.kind=="gain":
                fields.update(saturation=_clip(n.saturation*(1-profile.gain_rate*e.gain)),
                              activation=_clip(n.activation+profile.pulse*e.gain*(1-n.activation)))
            elif e.kind=="evidence":
                fields.update(activation=_clip(n.activation+profile.pulse*(1-n.activation)),
                              uncertainty=e.uncertainty,information_value=e.information_value)
            elif e.kind=="prediction":
                # Comparability is asserted by the owner using H01 target/coverage;
                # a target change starts a new estimate, never merges error series.
                same=n.target==e.target and n.samples>0
                short=((1-profile.error_short_rate)*n.error_short+profile.error_short_rate*e.error
                       if same else e.error)
                long=((1-profile.error_long_rate)*n.error_long+profile.error_long_rate*e.error
                      if same else e.error)
                square=((1-profile.error_long_rate)*n.error_square_long+profile.error_long_rate*e.error**2
                        if same else e.error**2)
                std=sqrt(max(0.,square-long**2))
                count=min(n.samples+1,2**53-1) if same else 1
                fields.update(target=e.target,error_short=short,error_long=long,samples=count,
                              error_square_long=square,
                              progress=(_clip((long-short)/profile.error_scale) if long-short>std else 0.) if count>=3 else None,
                              uncertainty=e.uncertainty)
            nodes.append(replace(n,**fields))
        out=replace(out,nodes=tuple(nodes),watermark=e.seq)
    return out


def forecast(state:State,dt:float,occupancy:float|None,edges=(),profile=Profile()):
    if not _optional(occupancy):
        raise ValueError("dynamics_occupancy")
    return advance(replace(state,occupancy=occupancy),dt,edges,profile)


def regulation_cost(state,profile=Profile()):
    """Only known soft estimates. Never a hard permission or budget."""
    if state.load is None:
        return None
    return max(0.,state.load-profile.preferred_load)**2


def nominate(state:State,options,profile=Profile()):
    """Produce eligible scores, never elect or activate an option."""
    nodes={n.id:n for n in state.nodes}
    out=[]
    for o in options:
        n=nodes.get(o.node)
        if not o.allowed or not n or not set(n.refs)<=set(o.refs):
            continue
        if state.load is not None and state.load>profile.load_ceiling and o.kind!="rest":
            continue
        interest=n.activation*(1-n.saturation)
        features=[("interest",interest)]
        value=interest
        for name,signal,scale in (("information_value",o.information_value if o.information_value is not None else n.information_value,.25),
                                  ("progress",n.progress,.25),("load",state.load,-profile.load_weight),
                                  ("risk",state.risk,-profile.risk_weight),("cost",o.cost,-profile.cost_weight),
                                  ("regulation_delta",o.regulation_delta,.20)):
            if signal is not None:
                features.append((name,signal))
                value+=signal*scale
        # Missing measurements are omitted, not fabricated; no grounded interest means no action.
        if value>=profile.min_value:
            out.append(Score(o.id,o.node,_clip(value),tuple(features)))
    return tuple(out)


def sync_nodes(state:State,current):
    """Exact source roots bind learned state. Changed or withdrawn roots reset it."""
    prior={n.id:n for n in state.nodes}
    if len(current)>MAX_NODES:
        raise ValueError("dynamics_node_limit")
    nodes=tuple(prior[n.id] if n.id in prior and prior[n.id].refs==n.refs else n
                for n in current)
    return replace(state,nodes=nodes)
