"""Optional owner-side trusted snapshot producer; no new observer, probe,
scheduler, grant or store. Accepts already-recorded actual authorized refs.
Use serially by the existing owner after its Runtime session has closed.
Private mappings also require the paired Host and current cited receipts.
"""
from dataclasses import dataclass
from ..codec import Rejected,canonical,require,key,public_data,name,uid
from .. import events,belief,runtime,probes
from .inbox import Observation
from .threads import Threads
from .journal import parents
from .cwm_read_service import _source

@dataclass(frozen=True)
class SourceMapping:
    source:str
    segment:str
    object:str
    domain:str
    thread:str
    effect:str
    def __post_init__(self):
        name(self.source);name(self.segment);probes.relative(self.object)
        uid(self.thread);name(self.effect,160)
        require(self.domain in ("synthetic", "private"), "cwm_producer_scope")

def _absence(r,ref,obj):
    row=r.store.ref(ref);raw=events.verify(r.store.control,r.store.adapter.original(r.db,ref))
    p=raw["payload"];d=p["detail"]
    require(row["branch"]==r.control.root and row["kind"]=="h01"and raw["kind"]=="h01.observation.recorded"and
            raw["producer"]=="observer"and raw["mode"]=="actual"and raw["branch_id"]==raw["identity_id"]and
            p["matcher"]=="file/v1"and p["object"]==obj and p["covered"]and d=={"exists":False},"cwm_absence_observation")
    q=belief.query(r.db,{"prop":{"predicate":"file.exists","args":[obj],"scope":"latest:world"}})
    require(q["status"]=="refuted"and not q.get("truncated"),"cwm_current_absence")
    n=q["nodes"][q["atom"]];s=n["summary"];negative=set(s.get("negative",()))
    exact={x["id"]for x in n["evidence"]if x["id"]in negative and x["active"]and
           x["class"]=="instrumented_observation"and x["owner"]=="observer"and x["access_scope"]=="identity"and
           x["ref_step"]==ref and x["created_ref"]==ref}
    require(not s.get("incomplete")and exact and negative==exact,"cwm_exact_absence")
    return raw["occurred_at"]

def _partial_invalidation(r,m,ref,prior):
    """A newer actual field probe explicitly withdrew prior exact displayed
    witness; neutral invalidation only, not missing file or new full snapshot.
    """
    require(prior is not None,"cwm_partial_no_prior")
    p=prior.data["observation"]
    from ..codec import parse
    v=parse(p["content"],4096)
    require(type(v)is dict and v.get("kind")=="instrumented_observation"and v.get("object")==m.object and
            p["source"]==m.source and p["segment"]==m.segment and p["domain"]==m.domain and
            p["effects"]==[m.effect]and p["threads"]==[m.thread],
            "cwm_partial_prior")
    raw=events.verify(r.store.control,r.store.adapter.original(r.db,ref))
    d=raw["payload"]["detail"];field=d.get("field")
    require(field in ("version","rule"),"cwm_partial_field")
    current=_source(r,ref,field)
    require(current["object"]==m.object and current["occurred_at"]>=p["occurred"],
            "cwm_partial_current")
    if v.get("status")=="snapshot_invalidated"and p["refs"]==[ref]:
        return current["occurred_at"]  # exact already signed neutral duplicate
    require(v.get("status")=="observed_snapshot"and len(p["refs"])==2,"cwm_partial_prior_snapshot")
    old=p["refs"][0 if field=="version"else 1]
    previous=events.verify(r.store.control,r.store.adapter.original(r.db,old))
    old_detail=previous["payload"]["detail"]
    require(previous["kind"]=="h01.observation.recorded"and previous["producer"]=="observer"and
            previous["mode"]=="actual"and previous["branch_id"]==previous["identity_id"]==r.control.root and
            previous["payload"]["matcher"]=="file/v1"and previous["payload"]["object"]==m.object and
            previous["payload"]["covered"]and old_detail.get("field")==field and
            old_detail.get("value")==v.get(field)and old_detail.get("sha256")==v.get("sha256"),"cwm_partial_old_exact")
    eid=key(old,"latest","file.field")
    e=r.db.execute("SELECT active,withdrawn_by,ref_step,created_ref,class,owner,access_scope FROM evidence WHERE id=?",(eid,)).fetchone()
    require(e and not e["active"]and e["withdrawn_by"]==ref and e["ref_step"]==old and e["created_ref"]==old and
            e["class"]=="instrumented_observation"and e["owner"]=="observer"and e["access_scope"]=="identity","cwm_partial_old_withdrawn")
    return current["occurred_at"]

def _current(r,m,refs,prior=None):
    require(type(refs)is tuple and len(refs)in(1,2)and len(set(refs))==len(refs),"cwm_observer_refs")
    if len(refs)==1:
        try:
            occurred=_absence(r,refs[0],m.object)
        except Rejected:
            occurred=_partial_invalidation(r,m,refs[0],prior)
        data=dict(kind="instrumented_observation",status="snapshot_invalidated",object=m.object,
                  current_rule=None,current_applicability="unknown",authority=None)
        coverage="covered"
    else:
        a,b=_source(r,refs[0],"version"),_source(r,refs[1],"rule")
        require(a["object"]==b["object"]==m.object and a["file_sha"]==b["file_sha"],"cwm_observer_object_revision")
        occurred=max(a["occurred_at"],b["occurred_at"])
        data=dict(kind="instrumented_observation",status="observed_snapshot",object=m.object,
                  version=a["value"],rule=b["value"],sha256=a["file_sha"]);coverage="sample"
    text=canonical(data);require(len(text)<=360,"cwm_observer_notice");public_data(text)
    return occurred,text,coverage

def _assert_owner(g,m):
    j=g.j
    if m.domain == "private":
        from .cwm_scope import checked, segment, OBSERVER
        require(j._domain == "private" and checked(g, m.thread) and m.source == OBSERVER
                and m.segment == segment(m.thread, m.object) and m.effect == "cwm." + m.segment,
                "cwm_observer_owner_scope")
        return j
    require(j._owner and j._owner[0]==j.instance and j._owner[1]==j.grant==g.grant.id and
            j._domain==m.domain==g.grant.purpose=="synthetic","cwm_observer_owner_scope")
    g.controls.check("monolith")
    t,w=Threads(j).get(m.thread)
    require(set(t.domains+w.domains)<={m.domain} and t.data["state"]!="archived","cwm_observer_thread")
    return j

def _prepare_publish(g,m,refs):
    """Trusted existing owner's explicit producer call, default absent from
    scheduler. No invocation from actor JSON. Caller serializes this source.
    Current exact signed receipts are re-read in a bounded native session;
    that lock is closed before ordinary async Inbox ingest. No global cursor
    freshness rule. Between-read-and-ingest independent writers remain a
    documented race; only actual same-effect Inbox commit invalidates old
    continuity requests.
    """
    j=_assert_owner(g,m);stream=key("segment",m.source,m.segment)
    old=j.get("stream",stream)
    prior=j.get("inbox",old.data["id"])if old else None
    if prior:
        evt=j.events.get(prior.ref);detail=j.detail(prior.ref)
        po=prior.data["observation"]
        exact=[x for x in detail["changes"]if x["collection"]=="inbox"and x["id"]==old.data["id"]]
        require(evt and evt["kind"]=="inbox.ingested"and evt["mode"]=="actual"and evt["branch"]==j.control.root and
                parents(evt,detail)==po["refs"]and len(exact)==1 and exact[0]["expected"]==0 and exact[0]["data"]==prior.data,
                "cwm_observer_prior_signed")
    # A handover retains stream ordering, never the old owner's display
    # authority. A new explicit citation needs its own signed notice.
    from .cwm_scope import current_notice, reading
    same = prior is not None and (m.domain == "synthetic" or current_notice(j, prior))
    # No native observation is made: drain/index existing signed trajectory.
    # Runtime session lock MUST close before waiting for ordinary Journal write.
    try:
        with (reading(j) if m.domain == "private" else runtime.session(j.control,now=j.clock)) as r:
            if m.domain == "private":
                from .cwm_sources import collect
                sources, _ = collect(r, g.cwm.basis(m.thread))
                require(sources.permits(dict(source=m.source, segment=m.segment, domain=m.domain,
                                             threads=[m.thread], refs=list(refs))), "cwm_source_not_cited")
            else:
                r.drain()
            occurred,text,coverage=_current(r,m,refs,prior if same else None)
    except Rejected:
        return dict(status="unavailable",published=False)
    _assert_owner(g,m)
    require(j.get("stream",stream)==old,"cwm_observer_prior_advanced")
    if prior:
        po=prior.data["observation"]
        require(po["source"]==m.source and po["segment"]==m.segment and po["domain"]==m.domain and
                po["effects"]==[m.effect]and po["threads"]==[m.thread]and old.data["phase"]in("final","edited"),
                "cwm_observer_mapping_conflict")
        # Only exact witness identity can duplicate. A new signed same-value
        # probe supersedes the former latest evidence, so still publish it.
        if same and po["refs"]==list(refs)and po["content"]==text and po["coverage"]==coverage:
            return dict(status="unchanged",published=False,ref=prior.ref,revision=po["revision"])
        require(occurred>=po["occurred"],"cwm_observer_time")
    revision=1 if old is None else old.data["revision"]+1
    observation=Observation(m.source,m.segment,revision,occurred,text,m.domain,
                    phase="final"if old is None else "edited",coverage=coverage,
                    effects=(m.effect,),threads=(m.thread,),refs=refs)
    # Actual application authority and dirty/durable dependency handling
    # remain Inbox.receive; no manual dependency edits or duplicate writes.
    return observation

async def publish_current(g,m,refs):
    try:prepared=_prepare_publish(g,m,refs)
    except Rejected:
        # Ordinary optional source/config refusal is local. A real stopped
        # owner is not hidden; an uncertain actual Inbox append never enters
        # this catch because it occurs below.
        g.controls.check_projection()
        return dict(status="unavailable",published=False)
    if isinstance(prepared,dict):return prepared
    ident=await g.inbox.receive(prepared)
    rec=g.j.get("inbox",ident,required=True)
    return dict(status="published",published=True,ref=rec.ref,revision=prepared.revision,
                source_refs=list(refs),effect_version=g.inbox.deps.version(m.effect))

def check_mapping(g,m):
    require(type(m)is SourceMapping,"cwm_observer_mapping_type")
    _assert_owner(g,m)

def select_maintenance_refs(r,m,captured):
    """Only exact refs returned by EXISTING authorized probe_pending calls.
    No retry, extra probe or history search. If actual same-cycle samples
    cannot form current pair or covered latest absence, export no candidate.
    """
    if not captured:return ()
    latest=captured[-1][1]
    try:
        _current(r,m,(latest,))
        return (latest,)
    except Rejected:pass
    by_field={field:ref for field,ref in captured}
    if "version"in by_field and "rule"in by_field:
        refs=(by_field["version"],by_field["rule"])
        try:
            _current(r,m,refs)
            return refs
        except Rejected:pass
    # A nominal pair can fail because the file genuinely changed between
    # the two actual probes. Forward only a captured still-current exact
    # field, never the incompatible pair. Owner partial invalidation STILL
    # requires the previous signed snapshot's same-field latest evidence
    # withdrawn_by == this exact ref. No chain chasing or inference.
    for field,ref in reversed(captured):
        if field not in ("version","rule"):continue
        try:
            if _source(r,ref,field)["object"]==m.object:return (ref,)
        except Rejected:pass
    return ()

async def publish_maintenance(g,m,result):
    """Used by Cognition.project after synchronous maintenance exits.
    Re-check current refs in a fresh native read session, close before Inbox.
    Missing/partial capture stays unavailable; no new observation invented.
    """
    try:check_mapping(g,m)
    except Rejected:
        g.controls.check_projection()
        return dict(status="unavailable",published=False)
    refs=result.get("cwm_actual_refs",())
    if result.get("backlog") or not refs:return dict(status="unavailable",published=False)
    return await publish_current(g,m,refs)
