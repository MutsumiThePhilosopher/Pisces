"""Model-facing context accounting for fresh, signed window grants.

Cold renders are reconstructible from authorized explicit material. A provider
also checks the *actual* payload, including any same-session protocol history.
The journal stores numbers and source hashes, never a second prompt.
"""
from __future__ import annotations

from threading import local

from .. import codex_rpc, meter
from ..codec import canonical, require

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


def fit_dialogue(prefix,fits):
    """Prefer recent complete messages. Retain the trigger, current notes and time."""
    if fits() or len(prefix)<3:
        return 0
    original=list(prefix)
    def keep(start):
        # Wrap the marker in a user record. Older dialogue is never presented
        # as if it followed the new question.
        marker="[Outside this context: "+str(start)+" earlier messages. Source: conversation history.]"
        prefix[:]=[dict(role="user",content=marker),*original[start:]]
    lo,hi=1,len(original)-2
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
