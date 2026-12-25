"""Model-facing context accounting for fresh, signed window grants.

Cold renders are reconstructible from authorized explicit material. A provider
also checks the *actual* payload, including any same-session protocol history.
The journal stores numbers and source hashes, never a second prompt.
"""
from __future__ import annotations

from threading import local

from .. import codex_rpc, meter
from ..codec import canonical, hashed, require

_state=local()


def counter(provider):
    # Per thread, bounded by Meter. Only numeric estimates keyed by digests.
    if not hasattr(_state,provider):
        setattr(_state,provider,meter.Meter(provider))
    return getattr(_state,provider)


def terra(system,messages):
    return codex_rpc.NATIVE_RULE+system,canonical(messages)


def terra_size(profile,system,text,receive):
    used,parts=counter("codex").terra(system,text,codex_rpc.TEXT_SCHEMA)
    return profile.measure(used,parts,receive)


def flash_size(profile,data):
    used,parts=counter("deepseek").flash(data)
    return profile.measure(used,parts,data["max_tokens"])


def cold(profile,system,messages,role,segment,seq,options):
    if profile.provider=="codex":
        base,text=terra(system,messages)
        return terra_size(profile,base,text,options["receive"])
    from .providers.deep_history import prompt_for,user_frame,payload
    enabled=profile.mode=="tools" and role=="monolith"
    items=[dict(role="system",content=prompt_for(system,enabled)),
           dict(role="user",content=user_frame(segment,0,seq,messages))]
    # 'stream' affects transport, never the prompt.
    body=payload(profile.model,options["effort"],options["receive"],items,
                 stream=True,enabled=enabled)
    size=flash_size(profile,body)
    size.update(cold_wire_bytes=len(canonical(body).encode()))
    return size


def check(block,profile,e,manifest):
    measured=cold(profile,block["system"],block["messages"],e["role"],e["segment"],e["seq"],e)
    require(measured==manifest.get("capacity") and measured["fits"] and
            measured.get("cold_wire_bytes",0)<=profile.wire_bytes,"context_contract")


def fit_dialogue(prefix,fits,trigger=None):
    """Prefer recent complete messages. Retain the trigger, current notes and time."""
    if fits() or len(prefix)<3:
        return 0
    original=list(prefix)
    def keep(start):
        # Wrap the marker in a user record. Older dialogue is never presented
        # as if it followed the new question.
        marker="[Outside this context: "+str(start)+" earlier messages. Source: conversation history.]"
        prefix[:]=[dict(role="user",content=marker),*original[start:]]
    last=len(original)-2
    if trigger is not None:
        # A notes request contains the reply after the incoming message.
        # A later message may already have arrived by the time notes run.
        last=min(last,trigger)
    if last<1:
        return 0
    lo,hi=1,last
    while lo<hi:
        m=(lo+hi)//2
        keep(m)
        if fits():
            hi=m
        else:
            lo=m+1
    keep(lo)
    return lo


def fit_turns(prefix,fits):
    """Drop only complete earlier exchanges if the full cold input cannot fit.

    The first native user message contains the run's instructions. Partial
    tool responses and an orphaned assistant turn are never synthesized.
    """
    if fits() or len(prefix)<4:
        return 0
    original=list(prefix)
    starts=[i for i,m in enumerate(original) if i>1 and m["role"]=="assistant"
            and original[i-1]["role"]=="user" and i+1<len(original)]
    if not starts:
        return 0
    def keep(pos):
        start=starts[pos]
        marker="\n\n[Outside this context: "+str(start-1)+" earlier messages. Source: native trajectory.]"
        prefix[:]=[dict(original[0],content=original[0]["content"]+marker),*original[start:]]
    lo,hi=0,len(starts)-1
    while lo<hi:
        mid=(lo+hi)//2
        keep(mid)
        if fits():
            hi=mid
        else:
            lo=mid+1
    keep(lo)
    return starts[lo]-1


def fit_focus(data,fits):
    """Project a workset only under measured pressure. Never write the projection back.

    Remove whole values largest first, leaving versioned references and a
    working read cursor. Restore any small values which fit afterwards.
    """
    view=data.get("focus")
    if not view or "material" not in view["workset"] or fits():
        return None
    work=view["workset"]
    fields={("material",k):v for k,v in work["material"].items()}
    for k,v in work.items():
        if k not in ("material","revision","schema"):
            fields["workset",k]=v
    for k in ("topic","goal","next_action","waiting","impression_status"):
        if k in view:
            fields["focus",k]=view[k]
    remaining=dict(view,workset=dict(work,material=dict(work["material"])))
    levels=dict(focus=remaining,workset=remaining["workset"],material=remaining["workset"]["material"])
    removed=remaining["outside_context"]=[]
    remaining["recover"]="continuity read (stdin JSON: page_bytes, then next)"
    data["focus"]=remaining
    dropped=[]
    for parent,k in sorted(fields,key=lambda k:len(canonical(fields[k]).encode()),reverse=True):
        del levels[parent][k]
        removed.append(parent+"."+k)
        dropped.append((parent,k))
        if fits():
            break
    else:
        data["focus"]=view
        return None
    for parent,k in reversed(dropped[:-1]):
        levels[parent][k]=fields[parent,k]
        name=parent+"."+k
        removed.remove(name)
        if not fits():
            removed.append(name)
            del levels[parent][k]
    return dict(kind="workset",why="capacity",refs=[view["work_ref"],view["thread_ref"]],
                hash=hashed(view),fields=sorted(removed),revision=view["revision"])


def fit_observations(prefix,coordinates,fits):
    """Omit or excerpt an oversized source, never a protocol message.

    A shell result is plain data in the native view. The original stdout
    and the complete provider receipt are immutable. On a cold rebuild,
    an excerpt is itself a complete, labeled JSON value with a new digest.
    """
    if not coordinates or fits():
        return []
    from .parts import SEP,slices
    groups={}
    candidates=[]
    for i,(item,group) in enumerate(zip(prefix,coordinates,strict=True)):
        if item["role"]!="user":
            continue
        pieces=[]
        for k,(coord,body) in enumerate(slices(item,group)):
            pieces.append(body)
            if coord["source"]:
                candidates.append((len(body),i,k))
        groups[i]=pieces
    losses=[]
    for _,i,k in sorted(candidates,reverse=True):
        lines=groups[i]
        old=coordinates[i][k]
        sid,v=old["source"],old["version"]
        source=lines[k]
        def install(count):
            row=dict(native_source=sid,source_version=v,offset=0,chars=len(source),
                     next_offset=count,excerpt=source[:count],reason="context_boundary",
                     recover="traj show "+sid+" --full")
            lines[k]=canonical(row)
            prefix[i]=dict(role="user",content=SEP.join(lines))
        install(0)
        if len(lines[k])>=len(source):
            lines[k]=source
            prefix[i]=dict(role="user",content=SEP.join(lines))
            continue
        ok=fits()
        lo=0
        if ok:
            hi=len(source)-1
            # Bound rescans of large UTF-8 and heavily escaped fields.
            for _ in range(14):
                if hi<=lo:
                    break
                mid=(lo+hi+1)//2
                install(mid)
                if fits():
                    lo=mid
                else:
                    hi=mid-1
            install(lo)
        coordinates[i][k]=dict(source=sid,chars=len(lines[k]),version=hashed(["user",lines[k]]))
        losses.append(dict(kind="native_part",why="capacity",refs=[sid],hash=v,
                           chars=len(source),shown_chars=lo))
        if ok:
            break
    return losses


def fit_material(data,prefix,sources,fits):
    """Fit the latest observation and working set together, keeping source proofs."""
    from .parts import retained
    original=list(prefix)
    pending=data["deltas"]

    def observations():
        prefix[:]=original
        coords=[list(group) for group in retained(sources,prefix)]
        return coords,fit_observations(prefix,coords,fits)

    if fits():
        return retained(sources,prefix),None,[]
    projected=fit_focus(data,fits)
    coords,lost=observations()
    # An oversized burst keeps its unshown cursor. The caller admits the
    # longest complete prefix of pending events after mandatory sources fit.
    if pending and not fits():
        data["deltas"]=pending[:1]
        if not fits():
            data["deltas"]=[]
    if not fits() and not projected:
        # Both the bare observation and work product can exceed the window.
        # Retain references for both, then restore the largest excerpt.
        projected=fit_focus(data,fits)
        if projected and lost:
            coords,lost=observations()
    data["deltas"]=pending
    return coords,projected,lost
