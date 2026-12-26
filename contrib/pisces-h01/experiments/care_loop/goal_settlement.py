"""Pure typed closure projection, never interprets arbitrary observation keys/text.

Receipt admission and current evidence authorization are host duties; model
proposals cannot be accepted as verified receipts or new goal authority.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .contracts import ConcernEvent,Opportunity,Concern
from .concerns import reduce,select_concerns

@dataclass(frozen=True)
class GoalReceipt:
    ref:str
    at:int
    scope:str
    subject:str
    goal:str
    source:str                  # owner | independent_outcome
    outcome:str                 # completed | refused | reopened | unknown
    verified:bool
    evidence_refs:tuple[str,...]
    opportunity:Opportunity|None=None  # fresh existing-goal support for reopen

@dataclass(frozen=True)
class GoalStatus:
    concern_id:str
    subject:str
    goal:str
    state:str                   # unknown | completed | refused | reopened
    receipt_ref:str|None
    at:int|None

@dataclass(frozen=True)
class Settlement:
    concerns:tuple[Concern,...]
    statuses:tuple[GoalStatus,...]
    withheld:frozenset[str]

    @property
    def eligible(self):
        return tuple(c for c in self.concerns if c.id not in self.withheld)

def _label(v):
    return type(v) is str and bool(v.strip()) and len(v)<=160

def _refs(v):
    if isinstance(v,(str,bytes)):raise ValueError("invalid refs")
    v=frozenset(v)
    if not all(map(_label,v)):raise ValueError("invalid refs")
    return v

def _bound(r):
    if (type(r) is not GoalReceipt or not all(map(_label,(r.ref,r.scope,r.subject,r.goal)))
            or type(r.at) is not int or r.at<0 or type(r.verified) is not bool
            or r.source not in ("owner","independent_outcome")
            or r.outcome not in ("completed","refused","reopened","unknown")
            or type(r.evidence_refs) is not tuple or not r.evidence_refs
            or not all(map(_label,r.evidence_refs)) or len(set(r.evidence_refs))!=len(r.evidence_refs)
            or r.ref in r.evidence_refs):
        raise ValueError("invalid typed outcome")
    if r.outcome in ("refused","reopened") and r.source!="owner":
        raise ValueError("only owner may refuse or reopen")
    if r.outcome!="reopened":
        if r.opportunity is not None:raise ValueError("unexpected opportunity")
    else:
        o=r.opportunity
        if (type(o) is not Opportunity or (o.subject,o.scope,o.goal)!=(r.subject,r.scope,r.goal)
                or o.observed_at!=r.at or not set(r.evidence_refs)<=set(o.refs)
                or r.ref not in o.refs):
            raise ValueError("reopen requires distinct fresh support for same goal")

def _derived(r,kind,at,target):
    # Disposable derived event coordinate; caller must never persist this
    # as a fact or use it as action authorization.
    tag=sha256(json.dumps([r.ref,kind,target,at],separators=(",",":")).encode()).hexdigest()
    return ConcernEvent("goal-proof:"+tag,at,r.scope,kind,target=target)

def project(events,receipts,*,scope,now,admitted_receipts,allowed_refs):
    """Current as-of closure view over the sole caller-admitted event stream.

    Latest admitted report supersedes earlier completion, even if it has since
    become unavailable/unverified. Withdrawn completion is unknown, not open
    action permission: withhold until explicit current resolution/reopen.
    Refusals are durable host-authorized controls, as native C03 rejects are.
    """
    if not _label(scope) or type(now) is not int or now<0:raise ValueError("invalid scope/as-of")
    admitted,allowed=_refs(admitted_receipts),_refs(allowed_refs)
    prefix=tuple(e for e in events if e.scope==scope and e.at<=now)
    # Base reducer validates ordering/control and canonical goal identity.
    all_support=set(allowed)
    for e in prefix:
        if e.kind=="observe":all_support.update(e.opportunity.refs)
    base=reduce(prefix,scope,now,all_support)
    known={(c.subject,c.goal):c for c in base}
    first={}
    for e in prefix:
        if e.kind=="observe":first.setdefault((e.opportunity.subject,e.opportunity.goal),e)
    seen={}
    history={}
    for r in receipts:
        if type(r) is not GoalReceipt:raise ValueError("typed receipt required")
        if r.scope!=scope or r.ref not in admitted:continue
        _bound(r)
        if r.at>now:continue
        if r.ref in seen:
            if seen[r.ref]!=r:raise ValueError("conflicting receipt ref")
            continue
        seen[r.ref]=r
        key=(r.subject,r.goal)
        if key not in known:
            continue
        if r.at<first[key].at and not (r.verified and r.outcome=="refused"):
            continue
        history.setdefault(key,[]).append(r)
    for group in history.values():
        group.sort(key=lambda r:r.at)
        if len({r.at for r in group})!=len(group):
            raise ValueError("ambiguous simultaneous settlement")
    refusals=[]
    before_nomination={}
    for key,group in history.items():
        opening=first[key]
        for r in group:
            if r.verified and r.outcome=="refused":
                # A prior owner refusal attaches as soon as the concern
                # exists, before any later native authorization or action.
                if r.at<opening.at:
                    before_nomination.setdefault(opening.ref,[]).append(
                        _derived(r,"reject",opening.at,known[key].id))
                else:
                    refusals.append(_derived(r,"reject",r.at,known[key].id))
    merged=[]
    for e in prefix:
        merged.append(e)
        merged.extend(before_nomination.get(e.ref,()))
    merged.extend(refusals)
    merged.sort(key=lambda e:e.at)
    after_refusals={c.id:c.state for c in reduce(merged,scope,now,all_support)}
    statuses=[]
    withheld=set()
    transient=[]
    cursor=max((e.at for e in merged),default=0)
    for key,c in known.items():
        group=history.get(key,[])
        latest=group[-1] if group else None
        state="unknown"
        if latest:
            r=latest
            current=(r.verified and {r.ref,*r.evidence_refs}<=allowed)
            prior_completed=any(q.verified and q.outcome=="completed" for q in group[:-1])
            if r.outcome=="refused" and r.verified:
                state="refused";withheld.add(c.id)
            elif r.outcome=="completed" and current:
                state="completed";withheld.add(c.id)
                # Closure is a CURRENT projection. Reapply to the latest
                # native event tick, not a new observation timestamp. This
                # prevents unrelated/generic observation from reopening.
                transient.append(_derived(r,"resolve",max(cursor,r.at),c.id))
            elif (r.outcome=="reopened" and current and
                  (prior_completed or any(q.verified and q.outcome=="refused" for q in group[:-1])
                   and after_refusals.get(c.id)!="closed")):
                previous={x for q in group[:-1] for x in (q.ref,*q.evidence_refs)}
                o=r.opportunity
                if not ({r.ref,*r.evidence_refs}&previous) and set(o.refs)<=allowed:
                    # Only a fresh explicit owner reopen. Native reducer
                    # still preserves pending actions/closed refusal.
                    tag=sha256(r.ref.encode()).hexdigest()
                    transient.append(ConcernEvent("goal-reopen:"+tag,max(cursor,r.at),scope,
                                                 "observe",o))
                    state="reopened"
                else:withheld.add(c.id)
            elif prior_completed or r.outcome in ("completed","reopened","unknown"):
                # No claim that it is resolved. Rechecking, not acting again,
                # is the safe response to lost/uncertain possible settlement.
                withheld.add(c.id)
        statuses.append(GoalStatus(c.id,c.subject,c.goal,state,
                                  latest.ref if latest else None,latest.at if latest else None))
    visible=reduce((*merged,*sorted(transient,key=lambda e:e.at)),scope,now,allowed)
    # Closed refusal dominates reopen or conflicting completion status.
    current={c.id:c for c in visible}
    checked=[]
    for s in statuses:
        c=current.get(s.concern_id)
        state=s.state
        if c and c.state=="closed":
            state="refused"
        elif state=="reopened":
            latest=history[(s.subject,s.goal)][-1]
            if not c or not {latest.ref,*latest.evidence_refs}<=set(c.refs):
                # Native replay may suppress a backdated/reused reopen
                # observation. Never treat the unrelated current concern as
                # authority to intervene after a possibly completed goal.
                state="unknown"
                withheld.add(s.concern_id)
        checked.append(GoalStatus(s.concern_id,s.subject,s.goal,state,s.receipt_ref,s.at))
    statuses=tuple(checked)
    withheld.update(c.id for c in visible if c.state in ("closed","resolved"))
    return Settlement(visible,statuses,frozenset(withheld))

def elect(settlement,*,allowed_refs,other_candidates=(),**options):
    """Use the same native attention selector; unknown closure cannot emit a task."""
    if type(settlement) is not Settlement:raise ValueError("settlement required")
    return select_concerns(settlement.eligible,allowed_refs=allowed_refs,
                           other_candidates=other_candidates,**options)

def active_for_effect(settlement,concern_id):
    """Host must recompute current projection immediately before C04 execute."""
    return next((c for c in settlement.eligible if c.id==concern_id and c.state=="active"),None)
