"""Scoped semantic compute; the owner-selected adapter remains authoritative."""
from dataclasses import dataclass
from ..codec import hashed, require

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


def choose_owner_backend(gate, inv):
    """Claim an eligible lane for a NEW local semantic session.

    Existing sessions continue under their recorded provider; moving one still
    requires the existing migration fences. A response never chooses a lane.
    """
    from ..codec import Rejected
    from .sessions import session_key
    from .threads import Threads
    if (not gate.cfg.image_cognition or inv.role!="monolith" or
            gate.j.get("session",session_key(inv.thread,inv.role)) or
            gate.j.get("migration",inv.thread)):
        return None
    t,w=Threads(gate.j).get(inv.thread)
    scopes=set(t.domains+w.domains)|set(inv.domains)|{gate.j._domain}
    lanes=gate.ledger.report()["providers"]
    choices=[]
    for name, lane in lanes.items():
        if lane["left"]<=0:
            continue
        try:
            profile=gate.sessions.check(name,inv.role,scopes)
        except Rejected:
            continue
        if gate.providers[name].external is not False:
            continue
        if "text" in capability_evidence(profile,gate.providers[name]):
            choices.append((name,lane))
    if not choices:
        return None
    return min(choices,key=lambda p:(-p[1]["left"], p[0]!=gate.grant.primary, p[0]))[0]
