"""Scoped proof of one native workspace election.

Only the existing Workspace publisher ranks and signs. This module nominates
native source coordinates before its capacity cut, then filters that one
selection for an eligible consumer. No independent scheduler or state store.
"""
from ..codec import Rejected, hashed, key, parse, require
from .cognition_attention import charge
from .scope import withdrawal_key

NATIVE={"common_observation":"observation","common_continuation":"continuation","common_recall":"recall","common_reflection":"reflect",
        "common_self_regulation":"self_regulation","common_social_context":"social_context"}
POOL_LIMIT=256


class BackgroundNotSelected(Rejected):
    """Current common board withheld an active local background request before reserve."""



def policy_bound(grant,manifest):
    """Wire markers must agree with the exact signed grant; never opt in from a packet."""
    projected=grant.scheduling.common_projection
    if "cwm_witnesses" in manifest or any(p.get("kind") == "cwm_review" for p in manifest["included"]):
        require(grant.research_inbox and grant.purpose == "private", "cwm_owner_scope")
    for part in manifest["included"]:
        if "common_projection" in part:
            require(projected and part["common_projection"] is True and "common_board" not in part,
                    "common_projection_scope")
        if projected:
            require("common_board" not in part,"common_projection_scope")

def scope(g):
    return ({d for p in g.grant.profiles for d in p.domains} if g.cfg.common_projection
            else {g.j._domain})


def in_scope(g, row):
    return bool(row and (set(row.domains)<=scope(g) if g.cfg.common_projection
                         else set(row.domains)==scope(g)))


def saved_intention(t,w):
    """Only explicit unfinished material; a title or page alone is no intention."""
    material=w.data["material"]
    continuation=material.get("continuations",())
    if not (continuation or t.data.get("next_action") or material.get("questions")
            or (t.data.get("goal") and material.get("open"))):
        return None
    value={k:t.data[k] for k in ("topic","goal","next_action") if t.data.get(k)}
    value.update((k,material[k]) for k in ("questions","open","position") if material.get(k))
    if continuation:
        value["last"]=continuation[-1]
    value.update(version=w.version,thread_revision=t.version)
    return value


def current_intention(j,t,w,allowed):
    """Only the exact current signed unfinished thread and material."""
    if (not t or not w or t.data["state"]=="archived"
            or not set(t.domains+w.domains)<=set(allowed)
            or j.get("followup",t.data["id"]) or j.get("migration",t.data["id"])):
        return None
    return saved_intention(t,w)


def intention_text(intent):
    # Labels preserve the distinction from observations or evidence. Do not
    # invent a reason, goal or a factual assertion out of a title/page.
    return "\n".join(k+": "+("\n".join(v) if isinstance(v,list) else v)
                     for k,v in intent.items() if k in
                     ("topic","goal","next_action","questions","open","position","last"))


def recall_query(g,tid,t,w,now):
    """Explicit local query; otherwise latest fresh addressed signed inbox head."""
    from .threads import presented_material
    text=" ".join(x for x in (t.data["topic"],t.data["goal"],
                             presented_material(g.j,w.data).get("note")) if x)[:512]
    if text.strip():
        return text,None
    # Only a signed current unified author may use the paired question as a
    # fallback query. An addressed non-author or unrelated inbox is not enough.
    if g.cfg.common_projection and g.cfg.unified_agency and g.grant.paired_dm:
        from .communication import CONVERSATION,pending
        dep=g.j.get("dependency",CONVERSATION)
        reply=pending(g.j,tid,dep.version) if dep else None
        row=g.j.get("inbox",reply.data["source"]) if reply else None
        if in_scope(g,reply) and in_scope(g,row):
            o=row.data["observation"]
            if (o["source"]=="paired.dm" and tid in o["threads"] and o["phase"] in ("final","edited")
                    and row.data["received"]+g.cfg.fresh_ms>now and o["content"][:512].strip()):
                return o["content"][:512],dict(inbox=reply.data["source"],ref=row.ref,
                                               reply=reply.data["id"],reply_ref=reply.ref)
    latest=None
    # Only current signed stream heads; do not rescan historical inbox text.
    for head in g.j.items("stream").values():
        if not in_scope(g,head) or head.data["phase"] not in ("final","edited"):
            continue
        ident=head.data["id"]
        row=g.j.get("inbox",ident)
        if not in_scope(g,row):
            continue
        o=row.data["observation"]
        if (tid in o["threads"] and o["source"]!="paired.dm"
                and o["phase"] in ("final","edited") and row.data["received"]+g.cfg.fresh_ms>now
                and o["content"][:512].strip()
                and (latest is None or latest[1].data["ordinal"]<row.data["ordinal"])):
            latest=ident,row
    if latest:
        ident,row=latest
        return row.data["observation"]["content"][:512],dict(inbox=ident,ref=row.ref)
    return "",None



def reflection_id(target,value):
    return key("common-native","common_reflection",target,value["id"]) if value["kind"]=="probe" else key("common-native","common_reflection",target)

def reflections(board):
    """Existing grounded active non-probe proposal, not a second idle selector."""
    j,g=board.j,board.g
    row,info,_=g.image_cognition._idle_state()
    active=info.get("active")
    marker=info.get("activation",{})
    if not active:
        from dataclasses import asdict
        out=[]
        for _,_,t,outcome in g.image_cognition.idle_candidates():
            if (outcome.kind not in ("wander","resume") and not (g.cfg.h02_dynamics and outcome.kind=="probe")) or outcome.scope!=j._domain:
                continue
            w=j.get("workset",outcome.thread)
            if not in_scope(g,t) or not in_scope(g,w) or not g.image_cognition.fresh_refs(outcome.refs,scope(g)):
                continue
            active=asdict(outcome)
            active["refs"]=list(active["refs"])
            out.append((w,outcome.thread,active,list(dict.fromkeys([w.ref,*outcome.refs,t.ref]))))
        return tuple(out)
    if marker.get("care_wake"):
        return ()  # The same Care publication carries the active plan.
    if (not in_scope(g,row) or not active or (active["kind"] not in ("wander","resume") and not (g.cfg.h02_dynamics and active["kind"]=="probe"))
            or active["scope"]!=j._domain or marker.get("epoch")!=j.epoch
            or marker.get("grant")!=j.grant or not g.image_cognition.fresh_activation(marker)
            or not g.image_cognition.fresh_plan(row,active,marker,scope(g))):
        return ()
    target=active["thread"]
    t,w=j.get("thread",target),j.get("workset",target)
    if (not in_scope(g,t) or not in_scope(g,w) or t.data["state"]!="runnable"
            or j.get("followup",target) or j.get("migration",target)
            or marker.get("workset")!=w.ref):
        return ()
    return ((row,target,dict(active),list(dict.fromkeys([row.ref,*active["refs"],t.ref,w.ref]))),)


def reflection(board):
    rows=reflections(board)
    return rows[0] if rows else None


def unactivated_preview(board,ident,row):
    """A signed, still-current preview cannot have been an active presentation."""
    from .workspace import seen
    item=row.data["content"]
    if item["kind"]!="common_reflection" or board.g.image_cognition._idle_state()[1].get("active"):
        return False
    t,w=board.j.get("thread",item["target"]),board.j.get("workset",item["target"])
    access=board.j.get("access",seen(item["target"],ident))
    return bool(t and w and t.data["state"]=="dormant" and item["refs"][0]==w.ref
                and not (access and access.data["ref"]==row.ref)
                and source_current(board,item))

def selected_reflection(board,thread,proposal=None):
    """Only the existing current board selection may admit an idle proposal."""
    selected=board.j.get("cursor","board")
    if not selected:
        return False
    for ident in selected.data["selected"]:
        row=board.j.get("workspace",ident)
        if (row and row.data["content"]["kind"]=="common_reflection" and board.alive(row,ident)
                and source_current(board,row.data["content"],thread)):
            if proposal is not None:
                from dataclasses import asdict
                value=asdict(proposal)
                value["refs"]=list(value["refs"])
                if row.data["content"]["data"]!=value:
                    continue
            return True
    return False



def observation_reader(g, recipients, thread=None):
    for tid in recipients:
        if thread is not None and thread != tid:
            continue
        recipient = g.j.get("thread", tid)
        if in_scope(g, recipient) and recipient.data["state"] != "archived":
            return True
    return False


def co_match_recalls(hits):
    """Carry two independently matched short worksets without asserting a relation."""
    from .cognition_memory import MULTIHOP_EXCERPT

    if len(hits) != 2:
        return hits
    first, second = hits
    if first["match"] != second["match"]:
        return hits
    for hit in (first, second):
        seed = hit["seed"]
        if (seed["kind"] != "workset" or seed["status"] != "active" or seed["truncated"]
                or hit["linked"] or hit.get("paths") or len(seed["excerpt"].encode()) > MULTIHOP_EXCERPT):
            return hits
    if first["seed"]["ref"] == second["seed"]["ref"]:
        return hits
    return [dict(first, linked=[second["seed"]], co_matched=True)]


def observation_priority(journal, row, ident):
    """Keep noteworthy observations ahead of passive desktop status samples."""
    from .desktop_bridge import SENSOR

    obs = row.data["observation"]
    if (obs["source"] == SENSOR and obs["coverage"] == "sample" and obs["phase"] == "final"):
        try:
            data = parse(obs["content"], 360)
        except Rejected:
            return .95
        if (isinstance(data, dict) and data.get("untrusted_application_text") is True
                and data.get("kind") in ("focus", "screen")
                and "exited" in data and (data["exited"] is None or data["exited"] is False)):
            # A confirmed Inbox presentation keeps its evidence available
            # without letting the same passive notice displace a new read.
            if all((cursor := journal.get("cursor", "shown."+thread))
                   and row.data["ordinal"] <= cursor.data["through"]
                   and ident not in cursor.data["exceptions"] for thread in obs["threads"]):
                return .62
            return .65
    return .95


def nominations(board, now, reader=None, audit=None):
    """Current sources only, no reader-specific replacement after selection."""
    from .workspace import optional
    j,g=board.j,board.g
    out=[]
    def append(kind,source,target,value,score,expiry=None,refs=None,inputs=None):
        require(len(out)<POOL_LIMIT,"common_nomination_limit")
        candidate=optional(kind,value,refs or [source.ref],j.events[source.ref]["ingested"],score)
        ident=reflection_id(target,value) if kind=="common_reflection" else key("common-native",kind,target)
        candidate.update(id=ident,target=target,expires_at=expiry)
        if inputs: candidate["inputs"]=inputs
        out.append(candidate)
    with j._mutex:
        for stream,head in j.items("stream").items():
            if not in_scope(g,head) or head.data["phase"] not in ("final","edited"):
                continue
            row=j.get("inbox",head.data["id"])
            if not in_scope(g,row) or not g.inbox.visible(row):
                continue
            obs=row.data["observation"]
            expiry=row.data["received"]+g.cfg.fresh_ms
            if obs["source"]=="paired.dm" or expiry<=now or not observation_reader(g, obs["threads"]):
                continue
            append("common_observation",row,stream,
                   dict(content=obs["content"][:360],revision=obs["revision"],phase=obs["phase"]),
                   observation_priority(j,row,head.data["id"]),expiry)
        for tid,w in j.items("workset").items():
            t=j.get("thread",tid)
            if (not in_scope(g,w) or not in_scope(g,t) or t.data["state"]=="archived"
                    or j.get("followup",tid) or j.get("migration",tid)):
                continue
            intent=saved_intention(t,w)
            if intent:
                append("common_continuation",w,tid,intent,.8,
                       refs=list(dict.fromkeys([w.ref,t.ref])))
        for row,target,value,refs in reflections(board):
            score=.84
            estimate=None
            if g.dynamics:
                from . import cognition_motivation as motivation
                # An already-authorized active proposal is not cancelled by
                # a changing soft score; its receipt must settle normally.
                estimate=g.dynamics.estimate(motivation.Proposal(**value))
                if estimate: score=estimate["value"]
            elif g.multi_reflections:
                from . import cognition_motivation as motivation
                from .grounded_motivation import observation
                _,_,state=g.image_cognition._idle_state()
                score=motivation.interest(state,motivation.Proposal(**value),
                         valid=lambda ref:bool(observation(j,ref,scope(g))))
            append("common_reflection",row,target,value,score,refs=refs,inputs={"h02":estimate} if estimate else None)
        if g.cfg.image_recall:
            # Query generation is producer-local nomination, not a second
            # attention election. Coalesce identical typed evidence for all
            # matching current query owners before the one board capacity cut.
            groups={}
            # Rotate from the existing signed service count, never from a
            # separately advancing recall cursor. Enumerate identifiers only;
            # inspect at most queue rows and query at most admitted readers.
            ids=sorted(k for c,k in j.records if c=="thread")
            focus=j.get("focus",g.grant.id)
            offset=(focus.data["count"] if focus else 0)%max(1,len(ids))
            ordered=ids[offset:]+ids[:offset]
            if reader in ids:
                ordered=[reader]+[tid for tid in ordered if tid!=reader]
            window=ordered[:g.cfg.queue]
            count=eligible=0
            foreground=False
            for tid in window:
                t=j.get("thread",tid)
                w=j.get("workset",tid)
                if (not in_scope(g,t) or not in_scope(g,w) or t.data["state"]!="runnable"
                        or j.get("followup",tid) or j.get("migration",tid)):
                    continue
                query,query_source=recall_query(g,tid,t,w,now)
                if not query.strip():
                    continue
                eligible+=1
                if count>=g.cfg.admitted:
                    continue
                count+=1
                foreground=foreground or tid==reader
                hits=g.image_cognition._memory(scope(g),query,include_intentions=True)
                for hit in co_match_recalls(hits):
                    base={k:v for k,v in hit.items() if k!="match"}
                    target=key("common-recall",hashed(base))
                    group=groups.setdefault(target,dict(hit=base,readers=[]))
                    group["readers"].append(dict(thread=tid,thread_ref=t.ref,
                                                  work_ref=w.ref,match=hit["match"],
                                                  **({"query_source":query_source} if query_source else {})))
            if audit is not None and (eligible>count or len(window)<len(ids)):
                # Operator-visible aggregates only; no deferred IDs or query
                # payloads enter either the board or a model prompt.
                audit.update(inspected=len(window), queried=count,
                             deferred_eligible=eligible-count,
                             uninspected=len(ids)-len(window),
                             foreground_reserved=foreground)
            for target,group in groups.items():
                require(len(out)<POOL_LIMIT,"common_nomination_limit")
                group["readers"].sort(key=lambda x:x["thread"])
                refs=sorted(recall_refs(group["hit"])
                            |{r for x in group["readers"] for r in (x["thread_ref"],x["work_ref"])}
                            |{r for x in group["readers"] for r in query_refs(x)})
                hit=group["hit"]
                seed=hit["seed"]
                priority=.68 if seed["kind"]=="impression" else .64
                if hit.get("co_matched") and any("exact" in item["match"] for item in group["readers"]):
                    # Independent exact evidence earns priority over a retained single recall.
                    priority=.67
                candidate=optional("common_recall",group,refs,
                                   j.events[seed["ref"]]["ingested"],priority)
                candidate.update(id=key("common-native","common_recall",target),target=target)
                out.append(candidate)
    return out


def pool(board, items, now, cap, reader=None, audit=None):
    if not cap:
        return []
    j,g=board.j,board.g
    # The existing source producers are bounded upstream; nothing here
    # silently discards an otherwise admissible candidate by ranking.
    from .association import common_pointer
    result=[]
    for c in items:
        if c["kind"]=="common_care_concern":
            continue
        if c["kind"]=="association":
            # The one permitted native-root exception. Do not relabel a raw
            # UUID as a signed workset, recall, belief or reflection.
            try:
                pointer=dict(kind=c["kind"],target=c["target"],refs=c["refs"],data=c["_data"])
                if c["id"]==key("access",c["target"]) and common_pointer(g,pointer):
                    result.append(c)
            except (Rejected,TypeError,ValueError,KeyError):
                continue
        elif c["refs"] and all(ref in j.events and set(j.events[ref]["domains"])<=scope(g) for ref in c["refs"]):
            result.append(c)
    result+=nominations(board,now,reader,audit)
    if g.cfg.self_model:
        from .self_model import nominations as self_nominations
        result += self_nominations(board, now)
    if views := getattr(g, "subject_views", None):
        contextual = [item for audience in views.readers if (item := views.candidate(audience))]
        if contextual:
            foreground = reader or max(contextual, key=lambda item: item["changed"])["target"]
            for item in contextual:
                # Retained material stays eligible for the single board, but
                # the active input earns task relevance over other readers.
                if item["target"] == foreground:
                    item["score"] = min(.99, item["score"] + .08)
            result.extend(contextual)
    if cap:
        from .care_candidate import candidates as care_candidates
        result+=care_candidates(board,now)
    require(len(result)<=POOL_LIMIT,"common_nomination_limit")
    return result


def shared_reader(board,thread):
    """Only the currently admitted author on the signed research channel."""
    g,j=board.g,board.j
    if not (thread and g.grant.research_inbox and g.grant.id==j.grant
            and j.control.identity.name=="pisces" and j.control.cfg["identity_scope"]=="single_user"
            and g._paired_image_transport()):
        return False
    runtime=j.get("runtime",j.grant)
    return bool(runtime and runtime.data.get("epoch")==j.epoch
                and runtime.data.get("state")=="admitted" and runtime.data.get("subject")==thread
                and not j.get("migration",thread) and not j.get("followup",thread))


def research_source_current(g,w):
    """Keep withdrawal and pending-write fences on alternate carriers too."""
    if not g.grant.research_inbox:
        return True
    return bool(w and g.inbox.deps.valid(w.data["versions"]))


def source_current(board, item, thread=None, *, check_sample=True):
    """For native additions, verify the exact current source and recipient."""
    j,g=board.j,board.g
    kind,target=item["kind"],item["target"]
    if not g.common_attention:
        return False
    if kind == "common_self_regulation":
        from .self_model import current
        return current(board, item, check_sample=check_sample)
    if kind=="common_care_concern":
        from .care_candidate import current
        return current(board,item,thread)
    if kind=="common_social_context":
        from .social_subjects import current
        return current(g, item, thread)
    if kind=="association":
        from .association import common_pointer
        return common_pointer(g,item)
    if kind=="common_observation":
        from .inbox import stream_fence
        if stream_fence(target) in g.inbox.deps.pending:
            return False
        head=j.get("stream",target)
        if not in_scope(g,head) or head.data["phase"] not in ("final","edited"):
            return False
        row=j.get("inbox",head.data["id"])
        if not in_scope(g,row) or item["refs"]!=[row.ref] or not g.inbox.visible(row):
            return False
        o=row.data["observation"]
        return (o["source"]!="paired.dm" and observation_reader(g, o["threads"], thread) and
                item["data"]==dict(content=o["content"][:360],revision=o["revision"],phase=o["phase"]))
    if kind=="common_continuation":
        t,w=j.get("thread",target),j.get("workset",target)
        if (not in_scope(g,t) or not in_scope(g,w) or t.data["state"]=="archived"
                or j.get("followup",target) or j.get("migration",target)
                or thread not in (None,target) and not (
                    shared_reader(board,thread) and research_source_current(g,w))
                or item["refs"]!=list(dict.fromkeys([w.ref,t.ref]))):
            return False
        intent=saved_intention(t,w)
        return bool(intent and item["data"]==intent)
    if kind=="common_reflection":
        return any(row[1]==target and thread in (None,target)
                   and item["data"]==row[2] and item["refs"]==row[3]
                   for row in reflections(board))
    if kind=="common_recall":
        from .threads import image_recall_live
        group=item["data"]
        if target!=key("common-recall",hashed(group["hit"])):
            return False
        readers=group["readers"]
        if (not readers or thread is not None and not any(x["thread"]==thread for x in readers)):
            return False
        seen=set()
        for x in readers:
            tid=x["thread"]
            t,w=j.get("thread",tid),j.get("workset",tid)
            if (tid in seen or not in_scope(g,t) or not in_scope(g,w)
                    or t.data["state"]!="runnable" or j.get("followup",tid)
                    or j.get("migration",tid) or (t.ref,w.ref)!=(x["thread_ref"],x["work_ref"])):
                return False
            _,query_source=recall_query(g,tid,t,w,j.clock())
            if query_source!=x.get("query_source"):
                return False
            seen.add(tid)
        sources,claims,intentions=recall_bindings(j,group["hit"])
        if g.grant.research_inbox and any(
                not research_source_current(g,j.get("workset",tid)) for tid in set(sources.values())):
            return False
        from .cognition_memory import _preview
        for preview in (group["hit"]["seed"],*group["hit"]["linked"]):
            if preview["kind"]!="intention":
                continue
            ref=preview["ref"]
            tid=sources[ref]
            t,w=j.get("thread",tid),j.get("workset",tid)
            intent=current_intention(j,t,w,scope(g))
            if not intent or (w.ref,t.ref)!=(ref,preview["thread_ref"]):
                return False
            exact=_preview(dict(ref=w.ref,kind="intention",thread_ref=t.ref,
                                text=intention_text(intent),status="active"))
            if preview!=exact:
                return False
        refs=recall_refs(group["hit"])|{r for x in readers for r in (x["thread_ref"],x["work_ref"])}
        refs.update(r for x in readers for r in query_refs(x))
        return set(item["refs"])==refs and image_recall_live(j,scope(g),sources,claims,intentions)
    return True



def query_refs(reader):
    source=reader.get("query_source") or {}
    return {source[k] for k in ("ref","reply_ref") if k in source}


def recall_publication(ident,content,score,until,reader):
    """One coalesced selected item, a separate narrow proof for each reader."""
    group=content["data"]
    hit=group["hit"]
    evidence=sorted(recall_refs(hit))
    body=dict(hit,match=reader["match"],source_refs=evidence)
    payload=dict(id=ident,kind="common_recall",reader=reader,body=body,score=score,until=until)
    roots=sorted(set(evidence)|{reader["thread_ref"],reader["work_ref"]}|query_refs(reader))
    return {"common_reader_publication":payload},roots

def recall_refs(hit):
    return {ref for row in (hit["seed"],*hit["linked"])
            for ref in (row["ref"],*([row["thread_ref"]] if row["kind"]=="intention" else []))}


def recall_bindings(j,hit):
    sources,claims,intentions={},{},{}
    bridges={path["via_claim"] for path in hit.get("paths",()) if "via_claim" in path}
    for row in (hit["seed"],*hit["linked"]):
        ref=row["ref"]
        tid=j.detail(ref)["facts"]["thread"]
        sources[ref]=tid
        if row["kind"]=="intention":
            intentions[ref]=row["thread_ref"]
        if row["kind"]=="impression" or ref in bridges:
            claims[ref]=tid
    return sources,claims,intentions


def publication(board,ident,row,thread=None, *, retired_sample=False):
    """Verify a narrow immutable certificate against the single current local board."""
    j,g=board.j,board.g
    selected=j.get("cursor","board")
    if not (row and selected and (retired_sample or ident in selected.data["selected"])):
        return None
    binding=row.data.get("publication")
    if not binding or not retired_sample and selected.data.get("publications",{}).get(ident)!=binding:
        return None
    content=row.data["content"]
    if retired_sample:
        from .self_model import output_notice, provider_notice, sampled_notice
        if not (sampled_notice(content) or output_notice(content) or provider_notice(content)):
            return None
    if content["kind"]=="common_recall":
        if not isinstance(binding,dict) or thread not in binding:
            return None
        matching=[x for x in content["data"]["readers"] if x["thread"]==thread]
        if len(matching)!=1:
            return None
        ref=binding[thread]
        expected,roots=recall_publication(ident,content,row.data["score"],row.data["until"],matching[0])
    else:
        ref=binding
        expected={"common_publication":dict(id=ident,content=content,score=row.data["score"],until=row.data["until"])}
        roots=content["refs"]
    if not isinstance(ref,str) or ref not in j.events:
        return None
    event=j.events[ref]
    if event["kind"]!="workspace.proposed" or event["epoch"]!=j.epoch or event["grant"]!=j.grant:
        return None
    detail=j.detail(ref)
    if detail["changes"] or detail["facts"]!=expected:
        return None
    from .journal import parents
    if content["kind"]=="association":
        # Exact signed publication still binds the two actual native source
        # coordinates; revalidate both at the same source-specific boundary.
        from .association import common_pointer
        if not common_pointer(g,content):
            return None
        labels={j._domain}
    else:
        if any(source not in j.events for source in roots):
            return None
        labels={j._domain}|{d for source in roots for d in j.events[source]["domains"]}
    if parents(event,detail)!=list(dict.fromkeys(roots)) or set(event["domains"])!=labels:
        return None
    return ref,event["domains"]


def eligible(board, ident, row, thread, role, allowed, *, check_sample=True, retired_sample=False):
    from .self_model import output_notice_current

    if row and row.data["content"]["kind"]=="association" and ident!=key("access",row.data["content"]["target"]):
        return False  # a raw pointer cannot nominate under a second identifier
    if row and row.data["content"]["kind"]=="common_reflection" and not board.g.image_cognition._idle_state()[1].get("active"):
        return False  # A proposal can compete before activation, not be presented as active.
    if not (role=="monolith" and in_scope(board.g,row) and board.alive(row,ident,check_sample=check_sample)
            and source_current(board,row.data["content"],thread,check_sample=check_sample)):
        return False
    if check_sample and not output_notice_current(board.g, row.data["content"]):
        return False
    if board.g.cfg.common_projection:
        proof=publication(board,ident,row,thread,retired_sample=retired_sample)
        return bool(proof and set(proof[1])<=set(allowed))
    return scope(board.g)<=set(allowed)


def carrier(ident,row,thread,proof=None):
    item=row.data["content"]
    kind=NATIVE.get(item["kind"],item["kind"])
    if item["kind"]=="common_reflection" and item["data"]["kind"]=="probe": kind="explore"
    coordinate,labels=proof or (row.ref,row.domains)
    refs=[coordinate]
    if kind=="recall" and item["kind"]=="common_recall":
        group=item["data"]
        reader,=[x for x in group["readers"] if x["thread"]==thread]
        hit=group["hit"]
        evidence=sorted(recall_refs(hit))
        refs=list(dict.fromkeys([coordinate,*evidence]))
        # Other query owners and their local context are never serialized.
        body=dict(hit,match=reader["match"],source_refs=evidence)
    else:
        body=dict(item["data"],source_refs=item["refs"])
        if item["kind"]=="common_care_concern":
            care=item["data"]
            sources=[r for r in item["refs"] if r!=care.get("authority_ref")]
            if "opportunity" in care:
                # Private disclosure permits only the exact operator-approved alias.
                body=dict(opportunity=care["opportunity"],source_refs=[] if "private" in labels else sources,
                          state="internal_assessment_only")
            else:
                body=dict(goal=care["goal"],source_refs=sources,state="internal_candidate_only")
                if "carried" in care:
                    body["carried"]=care["carried"]
        if item["kind"]=="common_continuation" and item["target"]!=thread:
            body.update(other_thread=item["target"],status="recorded_intention_not_current_activity")
        if kind=="explore":
            # Wire readout is a compact estimate, not exact source storage.
            # Avoid rendering long decimal runs as card-like text.
            body.update(estimated_only=True,information_gain=round(body["information_gain"],8),
                        cost=round(body["cost"],8))
    card=dict(id=key("image-common-card",ident,coordinate,hashed(body)),
              kind=kind,refs=refs,scope=list(labels),priority=row.data["score"],
              question=None,body=body)
    return card,dict(id=ident,ref=coordinate,hash=hashed(body))


def frame(board, inv, profile, slots, byte_cap):
    from .threads import Threads
    j,g=board.j,board.g
    with j._mutex:
        selected=j.get("cursor","board",required=True)
        t,w=Threads(j).get(inv.thread)
        allowed=set(t.domains+w.domains)|set(inv.domains)|{j._domain}
        for ref in inv.sources:
            if ref in j.events:
                allowed.update(j.events[ref]["domains"])
        require((allowed<=scope(g) if g.cfg.common_projection else allowed==scope(g))
                and allowed<=set(profile.domains) and inv.role=="monolith",
                "common_scope")
        cards,origins,deps=[],[],{}
        observation_pins={}
        recalls,recall_sources,recall_claims,recall_intentions={},{},{},{}
        background=None
        idle, status, _ = g.image_cognition._idle_state()
        plan = status.get("active") or {}
        activation = status.get("activation", {})
        care = activation.get("care_wake") if plan.get("thread") == inv.thread else None
        shared=False
        for ident in selected.data["selected"]:
            row=j.get("workspace",ident)
            if not eligible(board,ident,row,inv.thread,inv.role,allowed):
                continue
            item=row.data["content"]
            if (item["kind"] == "common_self_regulation"
                    and item["data"].get("proposal") == "prefer_feasible_fresh_lane"
                    and item["data"].get("provider") == profile.provider):
                # A request already on that lane can settle with the receipt
                # that supersedes this advice. Do not make its own result
                # depend on the old routing recommendation staying current.
                continue
            other=item["kind"]=="common_continuation" and item["target"]!=inv.thread
            if other and shared:
                continue
            card,origin=carrier(ident,row,inv.thread,publication(board,ident,row,inv.thread) if g.cfg.common_projection else None)
            if len(cards)>=slots or charge([*cards,card])>byte_cap:
                # Local packing/filtering only. Never choose an unelected replacement.
                continue
            cards.append(card)
            shared=shared or other
            origins.append(origin)
            deps.update(row.data["dependencies"])
            if item["kind"] == "common_observation":
                stream = j.get("stream", item["target"], required=True)
                observation = j.get("inbox", stream.data["id"], required=True).data["observation"]
                resource = withdrawal_key(observation["source"], observation["segment"])
                observation_pins[ident] = (resource, g.inbox.deps.version(resource))
            if item["kind"] == "common_reflection":
                live_row,_,active,_=reflection(board)
                background=dict(ref=live_row.ref,sources=active["refs"])
            if (care == [ident, row.ref] and g.image_cognition.fresh_activation(activation)
                    and g.image_cognition.fresh_plan(idle, plan, activation, allowed)):
                background = dict(ref=idle.ref, sources=plan["refs"])
            if row.data["content"]["kind"]=="common_recall":
                hit=row.data["content"]["data"]["hit"]
                sources,claims,intentions=recall_bindings(j,hit)
                recall_sources.update(sources)
                recall_claims.update(claims)
                recall_intentions.update(intentions)
                for x in (hit["seed"],*hit["linked"]):
                    if x["kind"]=="workset" and not x["truncated"]:
                        recalls[x["ref"]]=sources[x["ref"]]
        return dict(cards=cards,refs=sorted({x for c in cards for x in c["refs"]}),
                    dependencies=deps,observation_pins=observation_pins,event=selected.ref,
                    **({"common_projection":True} if g.cfg.common_projection else {"common_board":selected.ref}),
                    native_cards=origins,background=background,recalls=recalls,recall_sources=recall_sources,recall_claims=recall_claims,recall_intentions=recall_intentions)


def reader_scope(board,e):
    """Reconstruct the signed reader's current domain ceiling under the journal lock."""
    j,g=board.j,board.g
    if not (e and g.common_attention and g.cfg.common_projection and e.get("role")=="monolith"
            and e.get("epoch")==j.epoch and e.get("grant")==j.grant
            and e.get("provider") in g.grant.backends and e.get("thread") and e.get("request")):
        return None
    t,w=j.get("thread",e["thread"]),j.get("workset",e["thread"])
    unit=j.get("unit",e["request"])
    if not t or not w or not unit or any(k not in e or unit.data.get(k)!=e[k] for k in
            ("epoch","grant","thread","role","provider","session")):
        return None
    native=[x for x in unit.data["manifest"]["included"] if x["kind"]=="native"]
    if len(native)!=1:
        return None
    authorized=set(t.domains+w.domains)|set(native[0]["domains"])
    return authorized if authorized<=set(g.grant.backends[e["provider"]].domains) else None


def published_world_live(board,e,refs):
    """A retained projection binds the reader-specific publication, never the private row."""
    with board.j._mutex:
        allowed=reader_scope(board,e)
        if not allowed:
            return False
        for ident,coordinate in refs.items():
            row=board.j.get("workspace",ident)
            if not eligible(board,ident,row,e["thread"],e["role"],allowed):
                return False
            proof=publication(board,ident,row,e["thread"])
            if not proof or proof[0]!=coordinate:
                return False
        return True


def _only_advice_retired(j, prior_ref, current, retired):
    """For a full-board packet, its election may only lose the captured advice."""
    event = j.events.get(prior_ref)
    if not (retired and event and event["kind"] in ("workspace.broadcast", "workspace.selected")
            and event["boot"] == j.boot and event["epoch"] == j.epoch and event["grant"] == j.grant):
        return False
    prior = next((change["data"] for change in j.detail(prior_ref)["changes"]
                  if change["collection"] == "cursor" and change["id"] == "board"), None)
    return bool(prior and retired <= set(prior["selected"])
                and [ident for ident in prior["selected"] if ident not in retired] == current.data["selected"])


def live(board,e,part, *, presented=None, report_snapshot_change=False):
    """Validate selected carriers and settle a packet whose measured advice retired."""
    j,g=board.j,board.g
    with j._mutex:
        selected=j.get("cursor","board")
        scoped=part.get("common_projection") is True
        if not (g.common_attention and selected and scoped==g.cfg.common_projection):
            return False
        changed = not scoped and part["common_board"] != selected.ref
        if not scoped and not (part["refs"][-1] == part["common_board"] and set(part["domains"]) == scope(g)):
            return False
        if changed and presented is None:
            return False
        allowed=set(part["domains"])
        if scoped:
            authorized=reader_scope(board,e)
            if not authorized or not allowed<=authorized:
                return False
        seen,expected,retired=set(),set(),set()
        advice_changed = False
        from .self_model import output_notice_current, provider_notice, sampled_notice_current
        for proof in part["native_cards"]:
            ident=proof["id"]
            row=j.get("workspace",ident)
            retired_sample = ident not in selected.data["selected"]
            item = row.data["content"] if row else None
            stale_advice = (item and (retired_sample or presented is False)
                            and not (sampled_notice_current(g, item) and output_notice_current(g, item)
                                     and (not provider_notice(item) or source_current(board, item))))
            if retired_sample and not (presented is not None and stale_advice):
                return False
            if ident in seen or not eligible(board, ident, row, e["thread"], e["role"], allowed,
                                             check_sample=presented is None, retired_sample=retired_sample):
                return False
            signed = publication(board, ident, row, e["thread"], retired_sample=retired_sample) if scoped else None
            card, binding = carrier(ident, row, e["thread"], signed)
            if binding != proof:
                return False
            if presented is False and stale_advice:
                advice_changed = True
            seen.add(ident)
            expected.update(card["refs"])
            if retired_sample:
                retired.add(ident)
        if changed and not _only_advice_retired(j, part["common_board"], selected, retired):
            return False
        if not seen or set(part["refs"] if scoped else part["refs"][:-1]) != expected:
            return False
        if advice_changed:
            # Only a fully bound snapshot can be withdrawn as displaced advice.
            if report_snapshot_change:
                from .dynamics_view import SelfSnapshotChanged
                raise SelfSnapshotChanged("workspace_advice_changed")
            return False
        return True


def validate(part,data):
    """The manifest proof identifies the exact actual serialized card bodies."""
    cards=data.get("image_workspace")
    origins=part["native_cards"]
    scoped=part.get("common_projection") is True
    require(type(cards) is list and bool(cards) and part["hash"]==hashed(cards)
            and len(cards)==len(origins) and (scoped and "common_board" not in part or
                                               not scoped and part["refs"][-1]==part["common_board"])
            and len({x["id"] for x in origins})==len(origins)
            and set(part["refs"] if scoped else part["refs"][:-1])=={ref for c in cards for ref in c["refs"]},"common_carrier")
    for card,proof in zip(cards,origins,strict=True):
        expected=[proof["ref"]]
        if card["kind"]=="recall":
            expected=list(dict.fromkeys([*expected,*card["body"]["source_refs"]]))
        require(card["id"]==key("image-common-card",proof["id"],proof["ref"],proof["hash"])
                and card["refs"]==expected and hashed(card["body"])==proof["hash"]
                and set(card["scope"])<=set(part["domains"]),"common_carrier")
