"""Reconstructed post-reset C04.6 subset: synthetic verified source→conversion.

Not byte-identical to lost C04.5/.6. Caller supplies explicit standing format
goal, already admitted typed view, independently active concerns and read grant.
Never opens arbitrary files; uses C04 LocalFixture and caller-owned journal.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import csv, io, json
from .contracts import Candidate, Concern
from .intervention import Authority, execute
from .local_fixture import FormatGoal, VisibleRecords, propose_conversion, _unique_pairs, _records_valid

@dataclass(frozen=True)
class PreflightGrant:
    standing_goal:str
    read_goal:str
    source_key:str
    refs:tuple[str,...]

@dataclass(frozen=True)
class PreflightResult:
    reason:str
    read:object=None
    conversion:object=None
    measured:VisibleRecords|None=None

def parse_visible_source(raw, columns):
    """Parse actual admitted bytes, never a hidden expected artifact."""
    try:
        text=raw.decode("utf-8",errors="strict")
    except (UnicodeError,AttributeError):
        return None
    candidates=[]
    try:
        rows=list(csv.reader(io.StringIO(text,newline=""),strict=True))
        if rows and tuple(rows[0])==columns:
            data=tuple(tuple(row) for row in rows[1:])
            if _records_valid(columns,data): candidates.append(("csv",data))
    except csv.Error:
        pass
    try:
        data=json.loads(text,object_pairs_hook=_unique_pairs)
        if type(data) is list and all(type(r) is dict and set(r)==set(columns) for r in data):
            rows=tuple(tuple(r[col] for col in columns) for r in data)
            if _records_valid(columns,rows): candidates.append(("json",rows))
    except (ValueError,TypeError,KeyError):
        pass
    return candidates[0] if len(candidates)==1 else None

def pulse_source_preflight(goal,visible,read_concern,write_concern,authority,grant,fixture,journal,*,action_id,now,
                           utility_verified=False):
    """Preflight requires authority for both operations but never guesses effects.

    A fresh, independent readback updates the disposable visible record only
    for this pulse; this reconstruction does not recreate lost C01 revision log.
    """
    refs=frozenset(goal.refs)|frozenset(visible.refs)|frozenset(grant.refs)
    if (not utility_verified or goal.scope!=visible.scope or goal.scope!=authority.scope or
        read_concern.scope!=goal.scope or write_concern.scope!=goal.scope or
        grant.standing_goal!=goal.id or grant.read_goal==goal.id or
        read_concern.goal!=grant.read_goal or write_concern.goal!=goal.id or
        read_concern.state!="active" or write_concern.state!="active" or
        not refs or not refs<=authority.refs or not refs<=set(read_concern.refs) or not refs<=set(write_concern.refs) or
        not {goal.id,grant.read_goal}<=authority.goals or
        {goal.id,grant.read_goal}&authority.declined_goals or
        not {"check_info","prepare_draft"}<=authority.operations or
        goal.required_format not in {"csv","json"} or visible.represented_format not in {"csv","json"} or
        visible.represented_format==goal.required_format or not _records_valid(visible.columns,visible.rows)):
        return PreflightResult("no_authorized_visible_mismatch")
    read=Candidate(action_id+"-read",read_concern.id,goal.scope,grant.read_goal,tuple(sorted(refs)),
                   "check_info",(("key",grant.source_key),),"verify current source",.5,now+1)
    result=execute(read,read_concern,authority,fixture,journal,now=now,utility_verified=True)
    if result.state!="succeeded" or result.replayed:
        return PreflightResult("read_not_freshly_verified",result)
    try:
        raw=fixture.read_info_bytes(grant.source_key)
        effects=[e for e in fixture.effects if e.action_id==read.id]
        if len(effects)!=1 or (sha256(raw).hexdigest(),len(raw))!=(effects[0].digest,effects[0].byte_count):
            return PreflightResult("source_changed_after_verification",result)
    except (OSError,ValueError,RuntimeError):
        return PreflightResult("source_unavailable",result)
    parsed=parse_visible_source(raw,visible.columns)
    if parsed is None: return PreflightResult("source_format_unknown",result)
    fmt,rows=parsed
    fresh=replace(visible,represented_format=fmt,rows=rows)
    if fmt==goal.required_format:
        return PreflightResult("verified_already_satisfied",result,measured=fresh)
    candidate=propose_conversion(goal,fresh,write_concern,action_id=action_id+"-write",now=now)
    if candidate is None:
        return PreflightResult("no_conversion_proposal",result,measured=fresh)
    write=execute(candidate,write_concern,authority,fixture,journal,now=now,utility_verified=True)
    return PreflightResult("conversion_attempted",result,write,fresh)
