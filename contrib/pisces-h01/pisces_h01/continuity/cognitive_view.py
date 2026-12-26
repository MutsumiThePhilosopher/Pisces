"""Read-only, request-scoped view of explicitly shared work in one paired Pisces."""
from __future__ import annotations

from ..codec import fields, hashed, key, require
from . import feedback
from .scope import retired_steps
from .threads import Threads, workset_impression_stale, note_live

SCHEMA="pisces.shared_mind/1"
MATERIAL=("note","page","draft","position","open","questions","hypotheses")
WORKSPACE_KINDS=frozenset(("observation","belief","prediction_error","prediction_confirmation",
                          "coverage_gap","forecast","contradiction","instrument_sample"))


def authorized_reply(j, grant, inv, backend):
    unified=grant.scheduling.unified_agency and inv.role=="monolith"
    private=key("operator.private",j.control.root,j.instance)
    if not (grant.scheduling.shared_mind and grant.paired_dm and j.grant==grant.id
            and j.control.identity.name=="pisces" and j.control.cfg["identity_scope"]=="single_user"
            and (unified or inv.role=="responder" and inv.thread==private and inv.sources)):
        return None
    if unified:
        from .communication import CONVERSATION, pending
        stamp=j.get("dependency",CONVERSATION)
        row=pending(j,inv.thread,stamp.version) if stamp else None
        if not row:
            return None
        ident=row.data["id"]
    else:
        matches=[(i,row) for i,row in j.items("reply").items()
                 if row.ref in inv.sources and row.data["grant"]==grant.id and
                 row.data["epoch"]==j.epoch and row.data["state"]=="queued" and
                 row.data["thread"]==private and set(row.domains)<=set(backend.domains)]
        if len(matches)!=1:
            return None
        ident,row=matches[0]
    if row.data["thread"]!=private or not set(row.domains)<=set(backend.domains):
        return None
    obs=j.get("inbox",row.data["source"])
    if not obs or not set(obs.domains)<=set(backend.domains) or not feedback.live(j,row.data):
        return None
    o=obs.data["observation"]
    if (o["source"]!="paired.dm" or private not in o["threads"] or
            row.data["incoming"] not in o["refs"]):
        return None
    return ident, row, obs


def sources_in(j, refs, domains, retired):
    return all(r in j.events and r not in retired and
               set(j.events[r]["domains"])<=domains for r in refs)


def current_versions(j, versions, domains, retired):
    """Dependencies.snapshot records 0 until the first signed change."""
    for resource, version in versions.items():
        row=j.get("dependency",resource)
        if type(version) is not int or version!=(row.version if row else 0):
            return False
        if row and not sources_in(j,[row.ref],domains,retired):
            return False
    return True


def activity(j, tid):
    """Label only proven activity. An active service need not be doing compute."""
    row=j.get("thread",tid)
    services=[(i,s) for i,s in j.items("service").items() if
              s.data["thread"]==tid and s.data.get("role")=="monolith" and s.data["owner"]==j.epoch]
    ident,service=max(services,key=lambda it:j.events[it[1].ref]["seq"]) if services else (None,None)
    proofs=[row.ref]
    if service:
        proofs.append(service.ref)
    runtime=j.get("runtime",j.grant)
    focused=bool(runtime and runtime.data.get("epoch")==j.epoch and
                 runtime.data.get("subject")==tid and runtime.data.get("state")=="admitted")
    result=dict(thread=tid,focus=focused,state="unknown")
    if focused:
        proofs.append(runtime.ref)
    state=row.data["state"]
    if state in ("dormant","archived","waiting"):
        result["state"]={"dormant":"paused","archived":"archived","waiting":"waiting"}[state]
    elif service and service.data.get("state")=="active":
        units=[u for u in j.items("unit").values() if u.data["segment"]==ident and
               u.data["thread"]==tid and u.data["grant"]==j.grant]
        active=[(i,a) for i,a in j.items("action").items() if a.data["thread"]==tid and
                 a.data["grant"]==j.grant and a.data["request"] in {u.data["request"] for u in units}
                 and a.data["state"] in ("accepted","dispatching","running","cancel_requested","unknown")]
        if active:
            a=max((a for _,a in active),key=lambda x:j.events[x.ref]["seq"])
            proofs.append(a.ref)
            result["state"]="unknown" if a.data["state"]=="unknown" else "waiting_for_tool"
        else:
            inflight=[u for u in units if u.data["state"] in ("reserved","running","cancelling")]
            if inflight:
                u=max(inflight,key=lambda x:j.events[x.ref]["seq"])
                proofs.append(u.ref)
                result["state"]="computing" if u.data["state"]=="running" else u.data["state"]
            else:
                result["state"]="active"
    elif service and service.data.get("state")=="closed":
        reason=service.data.get("reason")
        result["state"]=("paused" if reason in ("idle_yield","yield","interrupted") else
                         "failed" if reason=="failed" else "unknown")
    elif service and service.data.get("state") in ("failed","unknown","interrupted"):
        result["state"]=service.data["state"]
    return result,proofs


def selected_subject(j,grant,reader,backend,board,card,reference):
    """A continuation selected for this reader is the only non-reply bridge."""
    from .common_workspace import eligible,publication,shared_reader
    if not (board and board.g.grant==grant and board.j is j and shared_reader(board,reader)
            and grant.backends.get(backend.provider)==backend):
        return None
    selected=j.get("cursor","board")
    row=j.get("workspace",card)
    if not (selected and card in selected.data["selected"] and row
            and row.data["content"]["kind"]=="common_continuation"
            and eligible(board,card,row,reader,"monolith",backend.domains)):
        return None
    target=row.data["content"]["target"]
    proof=publication(board,card,row,reader)
    if target!=reader and proof and proof[0]==reference and not j.get("migration",target):
        return target


def project(j, grant, inv, backend, board, *, frame=None):
    """Follow a signed paired request or one elected, visible continuation."""
    with j._mutex:
        if grant.research_inbox:
            if inv.role!="monolith" or not frame or not frame.get("common_projection"):
                return {}
            for item in frame["native_cards"]:
                subject=selected_subject(j,grant,inv.thread,backend,board,item["id"],item["ref"])
                if subject:
                    anchor=dict(election=item["id"],publication=item["ref"])
                    subjects=[subject]
                    base=[item["ref"]]
                    break
            else:
                return {}
        else:
            auth=authorized_reply(j,grant,inv,backend)
            if auth is None:
                return {}
            ident,reply,obs=auth
            anchor=dict(reply=ident,observation=obs.ref)
            subjects=[tid for tid in obs.data["observation"]["threads"] if tid!=reply.data["thread"]]
            base=[reply.ref,obs.ref]
        allowed=set(backend.domains)
        revoked=retired_steps(j)
        items=dict(work=[],focus=[],workspace=[])
        own_refs={}
        for tid in subjects:
            t,w=j.get("thread",tid),j.get("workset",tid)
            if not t or not w or j.get("followup",tid):
                continue
            if not sources_in(j,[t.ref,w.ref],allowed,revoked):
                continue
            focus,proofs=activity(j,tid)
            # Reserving this request changes its own service state immediately.
            if tid!=inv.thread and sources_in(j,proofs,allowed,revoked):
                items["focus"].append(dict(value=focus,refs=base+proofs,
                    binding=dict(**anchor,thread=tid,
                                 thread_ref=t.ref,focus=focus,focus_proofs=proofs)))
            deps=w.data["versions"]
            all_sources=[*w.data["coverage"],*w.data["origins"],*w.data["receipts"]]
            if not (sources_in(j,all_sources,allowed,revoked) and
                    current_versions(j,deps,allowed,revoked) and note_live(j,w.data)):
                continue
            portable=Threads(j).portable(tid)
            material={k:portable["workset"]["material"][k] for k in MATERIAL
                      if k in portable["workset"]["material"]}
            claim=portable["workset"]["material"].get("impression")
            claim_refs=[*claim["supports"],*claim["challenges"]] if claim else []
            if not (claim and sources_in(j,claim_refs,allowed,revoked) and
                    not workset_impression_stale(j,w.data)):
                claim=None
                claim_refs=[]
            value=dict(thread=tid,work_ref=w.ref,topic=portable["topic"],goal=portable["goal"],
                       next_action=portable["next_action"],waiting=portable["waiting"],material=material)
            if "note_source" in portable:
                value["note_source"]=portable["note_source"]
            if claim:
                value["impression"]=claim
            proof=list(dict.fromkeys([*base,t.ref,w.ref,*all_sources,*claim_refs]))
            own_refs[w.ref]=(tid,t.ref,proof)
            items["work"].append(dict(value=value,refs=proof,dependencies=list(deps),
                binding=dict(**anchor,thread=tid,thread_ref=t.ref,
                             work_ref=w.ref,impression=bool(claim),
                             **({"bound_note": True} if "note" in material and
                                w.data.get("note_observations") else {}))))
        cursor=j.get("cursor","board")
        # Joined readers already have the exact elected image on their wire.
        if board and cursor and board.cfg.broadcast and not grant.research_inbox:
            for bid in cursor.data["selected"]:
                row=j.get("workspace",bid)
                if not row or not board.alive(row,bid):
                    continue
                card=row.data["content"]
                if card["kind"] not in WORKSPACE_KINDS:
                    continue
                reported=card["refs"]
                # Separate role-sharing allow rule; never call visible as a
                # different role. Require an explicit current subject anchor.
                match=next((x for x in reported if x in own_refs),None)
                coordinate=row.ref
                if grant.scheduling.common_projection:
                    from .common_workspace import publication
                    proof=publication(board,bid,row)
                    if not proof:
                        continue
                    coordinate=proof[0]
                if not match or not sources_in(j,[coordinate,*reported],allowed,revoked):
                    continue
                tid,thread_ref,basis=own_refs[match]
                items["workspace"].append(dict(
                    value=dict(id=bid,ref=coordinate,kind=card["kind"],data=card["data"]),
                    refs=list(dict.fromkeys([*basis,coordinate,*reported])),
                    dependencies=list(row.data["dependencies"]),
                    binding=dict(**anchor,thread=tid,thread_ref=thread_ref,
                                 work_ref=match,card=bid,card_ref=coordinate)))
        for entries in items.values():
            for item in entries:
                item["domains"]=sorted({domain for ref in item["refs"] for domain in j.events[ref]["domains"]})
        return items



def workspace_carrier(image, frame, row):
    """Alias only a proven identical card which actually fits the wire."""
    value, proof = row["value"], row["binding"]
    identity = (value["id"], value["ref"])
    if identity!=(proof["card"],proof["card_ref"]) or "source_refs" in value["data"]:
        return None
    native=[x for x in frame["native_cards"] if (x["id"],x["ref"])==identity]
    if len(native)!=1:
        return None
    native,=native
    matches=[]
    for item in image:
        body=item["body"]
        roots=body.get("source_refs")
        if (item["kind"]==value["kind"] and item["refs"]==[value["ref"]]
                and hashed(body)==native["hash"] and type(roots) is list
                and proof["work_ref"] in roots and set(roots)<=set(row["refs"])
                and {k:v for k,v in body.items() if k!="source_refs"}==value["data"]):
            matches.append(item)
    return native if len(matches)==1 else None


def validate_workspace_proofs(manifest,data):
    """Reconstruct proof-only shared cards from the exact serialized carrier."""
    proofs=manifest["shared_workspace_proofs"]
    image=[x for x in manifest["included"] if x["kind"]=="image_workspace"]
    cards=data.get("image_workspace")
    require(type(proofs) is list and proofs and len(image)==1 and type(cards) is list
            and image[0]["hash"]==hashed(cards),"shared_workspace_proof")
    used=set()
    for part in proofs:
        fields(part,("kind","refs","domains","view","carrier","hash"))
        carrier=fields(part["carrier"],("id","ref","hash"))
        p=part["view"]
        ident,ref=carrier["id"],carrier["ref"]
        identity=(ident,ref)
        require(part["kind"]=="shared_workspace" and identity==(p["card"],p["card_ref"])
                and identity not in used and carrier in image[0]["native_cards"]
                and {ref,p["work_ref"],p["observation"],p["thread_ref"]}<=set(part["refs"])
                and set(part["refs"])<=set(manifest["refs"])
                and set(part["domains"])<=set(manifest["domains"])
                and not any((c["id"],c["ref"])==identity for c in data.get("shared_workspace",())),
                "shared_workspace_proof")
        matches=[c for c in cards if c["refs"]==[ref] and hashed(c["body"])==carrier["hash"]]
        require(len(matches)==1,"shared_workspace_proof")
        card,=matches
        roots=card["body"].get("source_refs")
        value=dict(id=ident,ref=ref,kind=card["kind"],
                   data={k:v for k,v in card["body"].items() if k!="source_refs"})
        require(type(roots) is list and p["work_ref"] in roots and set(roots)<=set(part["refs"])
                and hashed(value)==part["hash"],"shared_workspace_proof")
        used.add(identity)


def live(j, e, part, board, *, pending=()):
    """Check exact material and registered provenance rather than caller-supplied text."""
    if e["role"] not in ("responder","monolith"):
        return False
    with j._mutex:
        p=part["view"]
        domains=set(part["domains"])
        if "election" in p:
            if (not board or e["role"]!="monolith" or e["grant"]!=j.grant or e["epoch"]!=j.epoch
                    or p.get("publication") not in part["refs"] or "reply" in p
                    or selected_subject(j,board.g.grant,e["thread"],board.g.grant.backends[e["provider"]],
                                        board,p["election"],p["publication"])!=p["thread"]):
                return False
        else:
            reply=j.get("reply",p["reply"])
            obs=j.get("inbox",reply.data["source"]) if reply else None
            if not (reply and obs and obs.ref==p["observation"] and
                    reply.data["grant"]==e["grant"]==j.grant and reply.data["epoch"]==e["epoch"] and
                    reply.data.get("author" if e["role"]=="monolith" else "thread")==e["thread"] and feedback.live(j,reply.data)
                    and p["thread"] in obs.data["observation"]["threads"]):
                return False
        t,w=j.get("thread",p["thread"]),j.get("workset",p["thread"])
        if not t or not w or j.get("followup",p["thread"]):
            return False
        retired=retired_steps(j)
        if not sources_in(j,part["refs"],domains,retired):
            return False
        if p.get("work_ref"):
            if w.ref!=p["work_ref"] or t.ref!=p["thread_ref"]:
                return False
            if not note_live(j,w.data,pending):
                return False
            if not current_versions(j,w.data["versions"],domains,retired):
                return False
        if p.get("impression"):
            claim=w.data["material"].get("impression")
            if not claim or workset_impression_stale(j,w.data):
                return False
        if p.get("card"):
            row=j.get("workspace",p["card"])
            if not board or not row or not board.alive(row,p["card"]):
                return False
            coordinate=row.ref
            if board.cfg.common_projection:
                from .common_workspace import publication
                proof=publication(board,p["card"],row)
                if not proof or not set(proof[1])<=domains:
                    return False
                coordinate=proof[0]
            if coordinate!=p["card_ref"]:
                return False
            cursor=j.get("cursor","board")
            if not cursor or p["card"] not in cursor.data["selected"]:
                return False
        if "focus" in p:
            focus,proofs=activity(j,p["thread"])
            if focus!=p["focus"] or proofs!=p["focus_proofs"]:
                return False
        return True
