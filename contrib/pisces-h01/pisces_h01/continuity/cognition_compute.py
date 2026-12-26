"""Scoped semantic compute; the owner-selected adapter remains authoritative."""
from dataclasses import dataclass
from ..codec import Rejected, hashed, require

SUPPORTED = frozenset(("text","typed_tools","resumable","steer"))
VERIFIED = frozenset(("verified","probed"))


@dataclass(frozen=True)
class ComputeNeed:
    required: tuple = ("text",)
    evidence: tuple = ()
    versions: tuple = ()

    def __post_init__(self):
        require(all(type(x) is tuple for x in (self.required,self.evidence,self.versions)),
                "compute_need")
        require(all(isinstance(k,str) and k in SUPPORTED for k in self.required)
                and len(self.required)==len(set(self.required)), "compute_capability")
        require(all(isinstance(x,str) and x for x in self.evidence)
                and len(self.evidence)==len(set(self.evidence)), "compute_evidence")
        require(all(type(x) is tuple and len(x)==2 and isinstance(x[0],str)
                    and type(x[1]) is int and x[1]>=0 for x in self.versions)
                and len(self.versions)==len(dict(self.versions)), "compute_versions")


@dataclass(frozen=True)
class ComputePlan:
    provider: str
    semantic_hash: str
    required: tuple


def capability_evidence(profile, adapter):
    caps = getattr(adapter,"cap",{})
    result = {"text"}
    if profile.mode=="tools" and caps.get("tool_calls") in VERIFIED:
        result.add("typed_tools")
    if profile.mode=="codex_session" and caps.get("resume") in VERIFIED:
        result.add("resumable")
    if profile.mode=="codex_session" and caps.get("steer") in VERIFIED:
        result.add("steer")
    return result


def admit(gate, inv, packet, need=ComputeNeed()):
    e,m = packet.envelope,packet.manifest
    provider = e["provider"]
    require(type(need) is ComputeNeed and e["role"]==inv.role and e["thread"]==inv.thread
            and e["segment"]==inv.segment and e["grant"]==gate.grant.id
            and e["epoch"]==gate.j.epoch,"compute_binding")
    profile = gate.sessions.check(provider,inv.role,set(m["domains"]))
    packet.validate(profile)
    gate.controls.check(inv.role,e["fence"])
    require(gate.controls.room(inv.role),"time_margin")
    require(set(need.required)<=capability_evidence(profile,gate.providers[provider]),
            "compute_capability")
    shown = {ref for item in m["included"] for ref in item.get("refs",())
             if item.get("complete",True)}
    require(set(need.evidence)<=shown,"compute_evidence_missing")
    versions = dict(need.versions)
    require(all(e["readset"].get(k)==v for k,v in versions.items())
            and gate.inbox.deps.valid(versions),"compute_evidence_stale")
    lane = gate.ledger.report()["providers"][provider]
    require(gate.ledger.remaining()>0 and lane["left"]>0 and not gate.ledger.pending(),
            "compute_budget")
    return ComputePlan(provider,hashed(dict(role=inv.role,native=inv.native,
                        evidence=sorted(need.evidence),versions=versions,
                        capabilities=sorted(need.required))),need.required)


def known_unsent(unit):
    """A proven withdrawal can be reconsidered, never automatically retried."""
    r = unit.get("receipt") or {}
    return (unit.get("state")==r.get("state")=="rejected" and
            unit.get("accounting")=="withdrawn" and r.get("reason")=="changed_before_send" and
            type(r.get("calls")) is int and r["calls"]==0 and not r.get("usage") and
            not r.get("activity_hash") and unit.get("presented") is None and
            r.get("harness_end") is True and r.get("remote_end") is True)


class NoFeasibleLane(Rejected):
    """Fresh routing found no feasible backend at this boundary."""


def local_fresh_routing(gate):
    return (gate.cfg.image_cognition and gate.grant.purpose=="synthetic"
            and not gate.grant.managed_image and gate._local_image_transport())


def fresh_routing(gate):
    return (local_fresh_routing(gate) or
            gate.grant.research_inbox and gate._paired_image_transport())


def _mandatory_scope(gate,t=None,w=None,inv=None):
    scope={gate.j._domain}
    if t is not None:
        scope.update(t.domains+w.domains)
        if gate.cfg.worksets:
            for key,old in w.data["versions"].items():
                dep=gate.j.get("dependency",key)
                if dep and dep.version!=old:
                    scope.update(dep.domains)
    if inv is not None:
        scope.update(inv.domains)
        for ref in inv.sources:
            if ref in gate.j.events:
                scope.update(gate.j.events[ref]["domains"])
        for key in inv.prior_jobs:
            scope.update(gate.j.get("action",key,required=True).domains)
        if inv.invalid_proposal:
            scope.update(gate.j.get("unit",inv.invalid_proposal,required=True).domains)
        events = (gate.compiler.pair_digest,gate.grant.purpose=="private") if gate.grant.research_inbox else None
        for _,row in gate.inbox.relevant(inv.thread,events=events):
            scope.update(row.domains)
    return scope


def _feasible_lanes(gate,scope,role="monolith",native_max_output=None):
    import time
    from .providers.deepseek import DeepSeek
    lanes=gate.ledger.report()["providers"]
    choices=[]
    for name, lane in lanes.items():
        if lane["left"]<=0:
            continue
        try:
            profile=gate.sessions.check(name,role,scope)
            adapter=gate.providers[name]
            if adapter.external is not False:
                continue
            if isinstance(adapter,DeepSeek) and (adapter.revoked or adapter.active or time.monotonic()<adapter.cooldown):
                continue
            options=gate.grant.choices(name,role)
            receive=None if native_max_output is None else min(options["receive"],native_max_output)
            gate.ledger.capacity(name,receive)
        except Rejected:
            continue
        if "text" in capability_evidence(profile,adapter):
            choices.append((name,lane))
    return choices


def choose_owner_backend(gate,inv,*,profile=None,audit=None):
    """Feasible fresh lane. Never move a session, migrate or retry a task."""
    from .sessions import session_key
    from .threads import Threads
    from .context import native_request
    if (not fresh_routing(gate) or inv.role!="monolith" or inv.preferred_backend is not None
            or gate.j.get("session",session_key(inv.thread,inv.role))
            or gate.j.get("migration",inv.thread)):
        return None
    gate.controls.check(inv.role)
    require(not gate.draining,"drain_before_admission")
    require(gate.controls.room(inv.role),"time_margin")
    t,w=Threads(gate.j).get(inv.thread)
    native=native_request(inv.native,extended=gate.grant.native_history)
    choices=_feasible_lanes(gate,_mandatory_scope(gate,t,w,inv),inv.role,native["max_output"])
    if not choices:
        raise NoFeasibleLane("compute_no_feasible_lane")
    if gate.cfg.self_model and not (inv.retry_of or inv.prior_jobs or inv.invalid_proposal):
        from .self_model import recovery_lane
        alternate = recovery_lane(gate, choices)
        if alternate is not None:
            if audit is not None:
                audit["basis"] = "self_regulation"
            return alternate
    if audit is not None:
        measured=measured_order(gate,inv,choices,profile,audit)
        if measured is not None:
            return measured
    if gate.grant.research_inbox:
        # Preserve the signed first exploratory allocation. For a *new*
        # subject with no comparable timings, prefer the larger remaining
        # fraction. Neither spending probes nor duplicate calls are allowed.
        runtime=gate.j.get("runtime",gate.grant.id)
        first=bool(runtime and runtime.data.get("flash_exploration")==inv.thread
                   and runtime.data["subject"]==inv.thread and not gate.j.get("followup",inv.thread))
        if first and any(n=="deepseek" for n,_ in choices):
            if audit is not None:
                audit["basis"]="first_exploration"
            return "deepseek"
        # Capacity already checked both provider and common ceilings.
        # The monetary lane's reported "left" is clamped by the common
        # ceiling. Comparing it to the other lane's unclamped value would
        # charge every Terra reservation against Flash a second time.
        return min(choices,key=lambda p:(p[1]["units"]/p[1]["limit"],p[0]!=gate.grant.primary,p[0]))[0]
    return min(choices,key=lambda p:(-p[1]["left"], p[0]!=gate.grant.primary, p[0]))[0]


def prelaunch_possible(gate,tid=None):
    """Conservative scheduling hint; exact native receive/source is not known yet."""
    from .sessions import session_key
    from .threads import Threads
    if not fresh_routing(gate):
        return True
    with gate.j._mutex:
        if tid is not None:
            if gate.j.get("migration",tid):
                return True
            session=gate.j.get("session",session_key(tid,"monolith"))
            if session:
                # The lane remains pinned. Check only known ledger constraints,
                # never bind a new session or reserve an uncertain receive size.
                try:
                    gate.ledger.capacity(session.data["provider"])
                except Rejected as exc:
                    if str(exc) in ("rate_limit","permit_unavailable","provider_exhausted"):
                        return False
                    raise
                return True
            if gate.peer_relay:
                from .peer_relay import ticket
                relay=ticket(gate.j,tid)
                if relay and relay.data["state"]=="offered":
                    return True
        try:
            t,w=Threads(gate.j).get(tid) if tid is not None else (None,None)
            return bool(not gate.draining and gate.controls.room("monolith")
                        and _feasible_lanes(gate,_mandatory_scope(gate,t,w)))
        except Rejected:
            # Unknown input is not proof of a temporary lane block.
            return True

def route_profile(gate,inv):
    """Bounded comparable clean-text probes, not a model-quality score."""
    from .sessions import session_key
    from .threads import Threads
    from ..codec import canonical
    if (not gate.cfg.measured_routing or not fresh_routing(gate)
            or inv.role!="monolith" or inv.retry_of or inv.invalid_proposal or inv.prior_jobs
            or gate.j.get("session",session_key(inv.thread,inv.role)) or gate.j.get("migration",inv.thread)
            or not gate.grant.research_inbox and (inv.sources or inv.depends or inv.native_parts
                   or inv.dialogue_steps or gate.common_attention or any(gate.inbox.relevant(inv.thread)))):
        return None
    t,w=Threads(gate.j).get(inv.thread)
    scope=_mandatory_scope(gate,t,w,inv)
    if gate.grant.research_inbox:
        if not scope<=set(gate.grant.profiles[0].domains):
            return None
    elif scope!={"synthetic"}:
        return None
    def band(value):
        return len(canonical(value).encode()).bit_length()
    extra={}
    if gate.grant.research_inbox:
        # Only coarse shape goes into the hash. Never store messages, search
        # terms or model output in timing data.
        extra=dict(policy=gate.grant.fingerprint,sources=len(inv.sources),
                   parts=len(inv.native_parts),steps=len(inv.dialogue_steps),depends=len(inv.depends))
    return dict(footprint=dict(schema="pisces.route-footprint/1",key=hashed(dict(
        native_bytes=band(inv.native),messages=len(inv.native["messages"]),
        work_bytes=band(w.data["material"]),maximum=inv.native["max_output"],
        scope=sorted(scope),role=inv.role,**extra))),
        guard=dict(thread=t.ref,workset=w.ref),basis="explicit" if inv.preferred_backend else "quota")


def measured_order(gate,inv,choices,profile,audit):
    from statistics import median
    if not profile or len(choices)<2:
        return None
    names=[n for n,_ in choices]
    modes=("tools","codex_ephemeral") if gate.grant.research_inbox else ("text","codex_ephemeral")
    if any(gate.grant.backends[n].mode not in modes for n in names):
        return None
    opts={n:gate.grant.choices(n,inv.role) for n in names}
    limits={(o["effort"],min(o["receive"],inv.native["max_output"])) for o in opts.values()}
    if len(limits)!=1:
        return None
    effort,receive=limits.pop()
    groups={n:[] for n in names}
    for row in gate.ledger.current().values():
        u=row.data;r=u.get("receipt") or {};p=u.get("routing") or {};use=r.get("usage") or {};n=u.get("provider")
        if (n not in groups or p.get("footprint")!=profile or u.get("epoch")!=gate.j.epoch
                or gate.j.events[row.ref]["kind"]!="compute.terminal"
                or not (set(row.domains)<=set(gate.grant.backends[n].domains)
                        if gate.grant.research_inbox else set(row.domains)=={"synthetic"})
                or u.get("role")!=inv.role or gate.grant.research_inbox and not use
                or u.get("state")!="completed" or u.get("accounting")!="known" or u.get("presented") is None
                or u.get("retry_of") or u.get("manifest",{}).get("side_draft") or r.get("state")!="completed"
                or not r.get("remote_end") or not r.get("harness_end") or r.get("retries")!=0
                or not (r.get("calls")==1 or (u.get("mode")=="codex_ephemeral" and r.get("calls") is None))
                or u.get("effort")!=effort or u.get("receive")!=receive or u.get("elapsed_ms",0)<=0
                or u.get("model")!=gate.grant.backends[n].model or u.get("mode")!=gate.grant.backends[n].mode):
            continue
        groups[n].append((row,u,use))
    for n in names:
        groups[n]=sorted(groups[n],key=lambda x:gate.j.events[x[0].ref]["seq"],reverse=True)[:8]
    if min(map(len,groups.values()))<3:
        return None
    stats={}
    for n,rows in groups.items():
        v=[u["elapsed_ms"] for _,u,_ in rows]
        amounts=[u.get("amount") for _,u,_ in rows]
        cache=[x["cached"]/x["in_tok"] for _,_,x in rows if x.get("in_tok",0)>0 and "cached" in x]
        stats[n]=dict(count=len(rows),elapsed_ms=median(v),min_ms=min(v),max_ms=max(v),
            amount=median(amounts) if all(a is not None for a in amounts) else None,
            tariff=gate.grant.backends[n].tariff,cache_fraction=median(cache) if len(cache)==len(rows) else None,
            refs=[row.ref for row,_,_ in rows])
    audit["observed"]=stats
    win=min(names,key=lambda n:(stats[n]["elapsed_ms"],n));x=stats[win]
    if all(x["max_ms"]<stats[n]["min_ms"] and stats[n]["elapsed_ms"]-x["elapsed_ms"]>=25
           and x["elapsed_ms"]<=.8*stats[n]["elapsed_ms"] for n in names if n!=win):
        audit["basis"]="elapsed_ms_high_confidence"
        return win
    audit["basis"]="quota_low_confidence"
    return None
