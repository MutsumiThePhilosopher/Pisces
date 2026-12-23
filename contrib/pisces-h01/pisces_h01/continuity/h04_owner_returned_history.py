"""Pure H04 readout of already-authorized native owner results.
No db, ID resolution, permission issuance, model-call route or source read.
Caller must be existing trusted owner after its existing current guard."""
import hashlib,json
from pisces_h01.codec import Rejected,canonical
def require(x,m):
    if not x:raise Rejected(m)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def _bounded(body,budget):
    require(type(budget)is int and 512<=budget<=8192,"h04_budget")
    require(len(canonical(body).encode())<=budget,"h04_packet_bound")
    return dict(body,packet_digest=digest(body))
def trajectory_from_returned(result,refs,*,budget_bytes=4096):
    """Existing Job.job_tool op experience(kind=native) already performed
    native_recall and Job.check. Pure internal consumer; no new caller
    operation or arbitrary ID path. Return only same exact refs."""
    require(result.get("kind")=="native" and isinstance(result.get("records"),list),"native_result")
    allowed=set(refs);items=[]
    # Native memory/writing current file previews have no signed history refs.
    # They cannot become historical evidence, return no candidate.
    for r in result["records"]:
        ref=r.get("step")
        if ref not in allowed:continue
        require(r.get("untrusted") is True and type(r.get("sequence"))is int,"native_record")
        items.append(dict(ref=ref,sequence=r["sequence"],revision_status=r.get("revision_status"),
                          meaning="historical_native_material_not_verified_fact"))
    body=dict(schema="h04.owner-returned/1",kind="native_history",items=items,source_refs=sorted({i["ref"] for i in items}),
              original_result_digest=digest(result),goal_outcome="unknown",skill="unknown",authority=None,
              dispatch_authorized=False,presented=False)
    return _bounded(body,budget_bytes)
def episode_from_returned(result,authorized_refs,*,budget_bytes=4096):
    """Existing authorized NativeTrajectoryExperience result already read
    under current permit; no lookup or new source retrieval. All exposed
    source IDs must already be present in owner-authorized read set.
    Never treat episode group as verified self action."""
    require(result.get("status")=="native_trajectory_experience" and result.get("authority") is None,"episode_result")
    allowed=set(authorized_refs);episode=result["episode_id"]
    require(episode in allowed,"episode_unavailable")
    items=[]
    for r in result.get("members",[]):
        require(r["ref"] in allowed and r["untrusted"] is True,"source_not_authorized")
        items.append(dict(ref=r["ref"],sequence=r["sequence"],source_kind=r["source_kind"],
                          meaning=r["meaning"]))
    # Keep only already authorized related pointers; no re-read of them,
    # no new source requirement. Belief basis is omitted from this condensed
    # readout; existing native owner may separately inspect actual packet.
    relation_refs=set(result.get("linked",[])+result.get("later_links",[]))
    require(relation_refs<=allowed,"linked_source_not_authorized")
    refs=sorted({episode,*relation_refs,*[i["ref"] for i in items]})
    body=dict(schema="h04.owner-returned/1",kind="episode_history",episode_ref=episode,items=items,
              linked=result.get("linked",[]),later_links=result.get("later_links",[]),source_refs=refs,
              goal_outcome="unknown",skill="unknown",authority=None,dispatch_authorized=False,presented=False)
    return _bounded(body,budget_bytes)
def validate_returned(packet,original,refs):
    """Existing owner must have freshly checked permission/result before
    use; this compares pure readout only. Never substitute for Job.check."""
    try:
        if packet.get("kind")=="native_history":fresh=trajectory_from_returned(original,refs)
        elif packet.get("kind")=="episode_history":fresh=episode_from_returned(original,refs)
        else:return False
        return fresh==packet
    except (Rejected,ValueError,KeyError,TypeError):return False
