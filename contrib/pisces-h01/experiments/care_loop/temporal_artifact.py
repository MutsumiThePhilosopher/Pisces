"""V7: synthetic temporal goal projection and actual scoped artifact effects."""
from dataclasses import dataclass
from hashlib import sha256
import json
from .contracts import Concern
from .local_fixture import FormatGoal,VisibleRecords
from .local_care_preflight import PreflightGrant,pulse_source_preflight
from .intervention import Authority
from ..care_cp0.world import project

@dataclass(frozen=True)
class TemporalResult:
    reason:str
    result:object=None
    refs:tuple[str,...]=()

def pulse(events,authority,fixture,journal,attempted,*,subject,scope,now,mode="revised",utility_verified=False):
    """Only admitted synthetic view. Fresh read source key required for new evidence.
    attempted is caller-owned disposable projection of previously consumed
    pulses; no real persistent resume semantics claimed.
    """
    if mode not in {"revised","frozen"}:raise ValueError("mode")
    snapshot=project(events,subject=subject,scope=scope,now=now)
    by={b.key:b for b in snapshot.beliefs if b.status=="known" and set(b.evidence_refs)<=authority.refs}
    needed={"goal_format","target_key","current_format","source_key","records"}
    if not needed<=set(by):return TemporalResult("missing_current_evidence")
    if mode=="frozen":
        first=min((e.at for e in snapshot.visible_events if e.key=="goal_format"),default=now)
        old=project(events,subject=subject,scope=scope,now=first)
        initial={b.key:b for b in old.beliefs if b.status=="known"}
        if not {"goal_format","target_key"}<=set(initial):return TemporalResult("missing_frozen_goal")
        by["goal_format"]=initial["goal_format"];by["target_key"]=initial["target_key"]
    # Standing preferences must come from already admitted owner records, not tool reports.
    owner_refs={e.ref for e in snapshot.visible_events if e.source in {"user","operator"}}
    if any(not set(by[k].evidence_refs)<=owner_refs for k in ("goal_format","target_key")):
        return TemporalResult("goal_not_from_owner")
    refs=tuple(sorted({r for k in needed for r in by[k].evidence_refs}))
    if not set(refs)<=authority.refs:return TemporalResult("stale_goal_permission")
    marker=sha256(json.dumps([scope,refs]).encode()).hexdigest()[:24]
    if marker in attempted:return TemporalResult("no_new_evidence",refs=refs)
    attempted.add(marker)
    try:
        payload=json.loads(by["records"].value)
        cols=tuple(payload["columns"]);rows=tuple(tuple(row) for row in payload["rows"])
    except (TypeError,ValueError,KeyError):
        return TemporalResult("bad_visible_payload",refs=refs)
    goal=FormatGoal("care-goal",scope,by["goal_format"].value,by["target_key"].value,refs)
    visible=VisibleRecords(scope,by["current_format"].value,cols,rows,refs)
    grant=PreflightGrant(goal.id,"read-"+by["source_key"].value,by["source_key"].value,refs)
    read=Concern("r-"+marker,subject,scope,grant.read_goal,refs,"active",.8,0,now)
    write=Concern("w-"+marker,subject,scope,goal.id,refs,"active",.8,0,now)
    result=pulse_source_preflight(goal,visible,read,write,authority,grant,fixture,journal,
                                  action_id="v7-"+marker,now=now,utility_verified=utility_verified)
    return TemporalResult(result.reason,result,refs)
