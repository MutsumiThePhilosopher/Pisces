"""Default-off synthetic native nomination adapter, not production authority."""
from dataclasses import dataclass
from math import isfinite
from ..codec import key,hashed,uid,Rejected,parse,canonical
from .grounded_motivation import observation
from .inbox import stream_fence
from .journal import parents
from .scope import withdrawal_key

KIND="common_care_concern"
SOURCE="synthetic.care-observation"
MAX=16
HISTORY_MS=7*86_400_000
PURPOSE_FIELDS=("goal","issue","commitment")

@dataclass(frozen=True)
class CareReview:
    thread:str
    subject:str
    scope:str
    goal:str|None
    refs:tuple
    content_hashes:tuple
    priority:float
    expires_at:int
    authority_ref:str|None=None
    opportunity:str|None=None
    history:bool=False

def active(g):
    return bool(getattr(g,"care_reviews",None) is not None and
                g.j.control.cfg["identity_scope"]=="informed_test" and
                g.grant.purpose=="synthetic" and g.j._domain=="synthetic" and
                g.j.grant==g.grant.id and g.common_attention and
                not g.cfg.common_projection and not g.grant.paired_dm and
                not g.grant.research_inbox and not g.grant.managed_image and
                all(p.external is False and p.profile.domains==("synthetic",)
                    for p in g.providers.values()))

def _label(value,limit=160):
    return type(value) is str and 0<len(value)<=limit and value.isprintable()

REVIEW_SOURCE="synthetic.care-review"

def authority_coordinate(thread,subject,scope,goal,*,opportunity=None):
    if opportunity is None:
        segment=key("care-review",thread,subject,scope,goal)
    else:
        segment=key("care-opportunity-review",thread,subject,scope,opportunity)
    return segment,"care.review."+segment

def _authorization(board,review,now):
    """Strict generation is a synthetic fixture observer, not real user permission."""
    j,g=board.j,board.g
    ref=uid(review.authority_ref)
    event=j.events.get(ref)
    if (not event or event["kind"]!="inbox.ingested" or event["mode"]!="actual"
            or event["epoch"]!=j.epoch or event["grant"]!=j.grant
            or set(event["domains"])!={"synthetic"} or event["ingested"]>now):
        return None
    detail=j.detail(ref)
    entries=[c for c in detail["changes"] if c["collection"]=="inbox"]
    if len(entries)!=1 or set(parents(event,detail))!={j.control.root}:return None
    entry,=entries
    raw=entry["data"]["observation"]
    segment,resource=authority_coordinate(review.thread,review.subject,review.scope,review.goal,
                                          opportunity=review.opportunity)
    row=j.get("inbox",entry["id"])
    stream=key("segment",REVIEW_SOURCE,segment)
    head=j.get("stream",stream)
    if (not row or row.ref!=ref or not head or head.data["id"]!=entry["id"]
            or raw["source"]!=REVIEW_SOURCE or raw["segment"]!=segment
            or raw["domain"]!="synthetic" or raw["phase"] not in ("final","edited")
            or raw["coverage"]!="covered" or raw["threads"]!=[review.thread]
            or raw["refs"] or raw["effects"]!=[resource]):
        return None
    generation=raw["revision"]
    expected=dict(schema="pisces.care.synthetic-review/1",grant=j.grant,epoch=j.epoch,
                  thread=review.thread,subject=review.subject,scope=review.scope,
                  goal=review.goal,allowed=True,generation=generation)
    if review.history:
        expected["history"]=True
    if review.opportunity is not None:
        expected.pop("goal")
        expected.update(schema="pisces.care.synthetic-opportunity-review/1",
                        opportunity=review.opportunity, purpose="assessment_only",
                        evidence_digest=hashed([list(review.refs),list(review.content_hashes),
                                                review.priority,review.expires_at]))
    if canonical(parse(raw["content"],8192))!=canonical(expected):return None
    # A refusal or deletion can arrive without repeating the allow record's
    # advertised effects. The authority stream starts fencing at receipt.
    dependencies=g.inbox.deps.snapshot((resource,stream_fence(stream)))
    return (ref,generation,dependencies,event["ingested"])

def _one(board,review,now):
    from .workspace import optional
    j,g=board.j,board.g
    if (type(review) is not CareReview or not all(_label(x) for x in
            (review.subject,review.scope)) or
            type(review.refs) is not tuple or type(review.content_hashes) is not tuple or
            not 1<=len(review.refs)<=32 or len(review.refs)!=len(review.content_hashes) or
            type(review.priority) not in (int,float) or not isfinite(review.priority) or
            not 0<review.priority<=1 or type(review.expires_at) is not int or
            not now<review.expires_at):
        return None
    strict=g.care_review_epoch
    if type(review.history) is not bool or review.history and (not strict or review.opportunity is not None):
        return None
    if review.opportunity is None:
        if not _label(review.goal):
            return None
    elif review.goal is not None or not strict or not _label(review.opportunity):
        return None
    uid(review.thread)
    for ref in review.refs: uid(ref)
    if len(set(review.refs))!=len(review.refs):return None
    t=j.get("thread",review.thread)
    if (not t or set(t.domains)!={"synthetic"} or t.data["state"]=="archived"
            or j.get("migration",review.thread) or j.get("followup",review.thread)):
        return None
    valid_until=[]
    source_resources=set()
    samples={}
    for ref,digest in zip(review.refs,review.content_hashes,strict=True):
        if not _label(digest,64):return None
        live=observation(j,ref,{"synthetic"},allow_edits=True)
        if not live:return None
        raw,parents=live
        e=j.events[ref]
        if (e.get("mode")!="actual" or e["ingested"]>now
                or raw["source"]!=SOURCE or raw["domain"]!="synthetic" or
                raw["threads"]!=[review.thread] or raw["refs"] or raw["effects"]
                or parents!={j.control.root} or hashed(raw["content"])!=digest):
            return None
        if strict:
            stream=key("segment",raw["source"],raw["segment"])
            source_resources.update((stream_fence(stream),withdrawal_key(raw["source"],raw["segment"])))
        packet=parse(raw["content"],8192)
        if (type(packet) is not dict or set(packet)!={"schema","sample"} or
            packet["schema"]!="pisces.care.synthetic-observation/1" or
            type(packet["sample"]) is not dict):return None
        sample=packet["sample"]
        if (set(sample)!={"subject","scope","key","value","valid_until","confidence"}
                or sample["subject"]!=review.subject or sample["scope"]!=review.scope
                or not _label(sample["key"]) or sample["value"] is not None and
                    (type(sample["value"]) is not str or len(sample["value"])>4096)
                or type(sample["confidence"]) not in (float,int)
                or not isfinite(sample["confidence"]) or not 0<=sample["confidence"]<=1):
            return None
        expiry=sample["valid_until"]
        if expiry is not None:
            if type(expiry) is not int or expiry<=now:return None
            valid_until.append(expiry)
        if review.history:
            parts=sample["key"].rsplit("/",1)
            if (len(parts)!=2 or not all(parts) or sample["key"] in samples
                    or e["instance"]!=j.instance or not 0<e["epoch"]<=j.epoch
                    or now-max(e["ingested"],raw["occurred"])>=HISTORY_MS
                    or raw["occurred"]>now):
                return None
            samples[sample["key"]]=sample
    changed=max(j.events[r]["ingested"] for r in review.refs)
    authority=_authorization(board,review,now) if strict else None
    if strict and not authority or not strict and review.authority_ref is not None:return None
    if review.history:
        topic={label.rsplit("/",1)[0] for label in samples}
        if len(topic)!=1:return None
        topic,=topic
        purpose=next((samples[topic+"/"+f] for f in PURPOSE_FIELDS if topic+"/"+f in samples),None)
        phase=samples.get(topic+"/phase")
        if (not purpose or purpose["value"]!=review.goal or purpose["confidence"]<=0
                or phase and phase["value"]!="reopened"):
            return None
        recertified_until=authority[3]+g.cfg.fresh_ms
        source_until=min(j.events[r]["ingested"]+HISTORY_MS for r in review.refs)
        expires=min(review.expires_at,recertified_until,source_until,*valid_until)
    else:
        expires=min(review.expires_at,min(j.events[r]["ingested"]+g.cfg.fresh_ms
                    for r in review.refs),*valid_until)
    if expires<=now:return None
    proof=hashed([j.grant,j.epoch,review.thread,review.subject,review.scope,review.goal,
                  list(review.refs),list(review.content_hashes),review.expires_at,
                  *([authority[0],authority[1]] if authority else [])])
    data=dict(review_digest=proof)
    if review.opportunity is None:
        data["goal"]=review.goal
    else:
        data["opportunity"]=review.opportunity
    sources=list(review.refs)
    if authority:
        data.update(authority_ref=authority[0],authority_generation=authority[1])
        sources.append(authority[0])
    if review.history:
        # The candidate exposes only the one scoped evidence field. Its
        # presence is a view of evidence, never an action recommendation.
        need=samples.get(topic+"/need")
        carried=dict(need_state="unspecified")
        if need and need["confidence"]>0:
            value=need["value"]
            # This synthetic route has no empirically calibrated confidence
            # scale. Only a fully affirmed value can be shown as a basis for
            # help. An uncertain value just exposes the information gap.
            if value is None or need["confidence"] < 1:
                carried["need_state"]="unknown"
            elif len(value)<=160:
                carried.update(need_state="reported",value=value)
        data["carried"]=carried
    item=optional(KIND,data,sources,changed,review.priority)
    item.update(id=key("native-care-candidate",proof),target=review.thread,expires_at=expires)
    if authority:
        # Keep the exact current samples fenced even when the wire carries
        # only the Care card. Another task's withdrawal has no such edge.
        dependencies=g.inbox.deps.snapshot(source_resources)
        dependencies.update(authority[2])
        if not g.inbox.deps.valid(dependencies):
            return None
        item["care_dependency"]=dependencies
    return item

def candidates(board,now):
    g=board.g
    if not active(g):
        labels = getattr(g, "personal_archive_labels", None)
        if labels is None:
            return []
        from .personal_runtime import ApprovedLabels, nominations as migrated
        try:
            if type(labels) is ApprovedLabels:
                return migrated(board, labels.profile, now, labels=labels)
        except (Rejected, ValueError, KeyError, TypeError, AttributeError):
            pass
        return []
    from .impression_care import ResumeScope, nominations
    from .personal_runtime import MountedProfile, nominations as migrated
    try:
        reviews=g.care_reviews()
        if type(reviews) is not tuple or len(reviews)>MAX:return []
        out={}
        for review in reviews:
            try:
                if type(review) is ResumeScope:
                    rows = nominations(board, review, now)
                elif type(review) is MountedProfile:
                    rows = migrated(board, review, now)
                else:
                    row = _one(board, review, now)
                    rows = [row] if row else []
            except (Rejected, ValueError, TypeError, KeyError, AttributeError):
                continue
            for row in rows:
                if row["id"] in out or len(out) >= MAX:
                    return []
                out[row["id"]] = row
        return list(out.values())
    except Exception:return []

def current(board,item,thread=None):
    if item["kind"]!=KIND or thread is not None and item["target"]!=thread:
        return False
    return any(item==dict(kind=c["kind"],refs=c["refs"],target=c["target"],
                          changed=c["changed"],data=c["_data"])
               for c in candidates(board,board.j.clock()))
