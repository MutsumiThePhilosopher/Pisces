"""Source coordinates for Headlong's merged messages. No text parsing for authority."""
from __future__ import annotations

from .. import meter
from ..codec import array, fields, hashed, one, require, uid
from .journal import integer

SEP="\n---\n"


def unframe(block,proofs):
    """Remove local jq coordinates before any application or provider render.

    Body strings may contain arbitrary separators or look like instructions,
    source IDs or older receipts. Only the launcher's own verified action
    record can associate a row with a provider tool call.
    """
    parts=[]
    raw=[]
    seen=set()
    for item in array(block["messages"],meter.PROTOCOL_ROWS,1):
        fields(item,("role","content"),("parts",))
        role=one(item["role"],("user","assistant"))
        text=item["content"]
        require(type(text) is str,"native_type")
        raw.append({"role":role,"content":text})
        group=[]
        i=0
        for row in array(item.get("parts",[[None,len(text)]]),meter.PROTOCOL_ROWS,1):
            sid,size=array(row,2,2)
            end=i+integer(size,0,len(text))
            require(end<=len(text) and (not i or text[i-len(SEP):i]==SEP),"source_extent")
            version=hashed([role,text[i:end]])
            key=dict(source=sid,chars=size,version=version)
            if sid is not None:
                require(uid(sid) not in seen,"duplicate_native")
                seen.add(sid)
                proof=proofs.get(sid)
                # A redacted, clipped or changed rendering is a distinct observation.
                if proof and proof["version"]==version:
                    key["receipt"]=proof["receipt"]
            group.append(key)
            i=end+len(SEP)
        require(i==len(text)+len(SEP),"source_extent")
        parts.append(group)
    return dict(block,messages=raw),tuple(parts)


def link(role,call,raw,command,record=None):
    """A full, lossless bin/context version eligible for same-provider dedup."""
    if role=="assistant":
        body="```bash\n"+command.rstrip("\n")+"\n```"
        projected=hashed(command)
    else:
        # Same ordered keys, trailing newline treatment, and empty fields as
        # render_step in bin/context. A format change defaults to redelivery.
        keys=("exit","operation","stderr","stdout","tool")
        body="\n\n".join("["+k+"]\n"+v for k in keys
                         if (v:=str(record[k]).rstrip("\n")))
        projected=hashed(raw)
    return dict(version=hashed([role,body]),receipt=[call,projected])


def retained(rows,prefix):
    if not rows:
        return []
    if len(prefix)==len(rows):
        return list(rows)
    # The compiler replaces the initial prompt's tail with the exact size
    # of the omission. It no longer has the preceding version's identity.
    msg=prefix[0]
    return [[dict(source=None,chars=len(msg["content"]),
                  version=hashed([msg["role"],msg["content"]]))],*rows[1+len(rows)-len(prefix):]]


def slices(item,group):
    role,text=item["role"],item["content"]
    pos=0
    for key in group:
        end=pos+integer(key["chars"],0,len(text))
        body=text[pos:end]
        require(end<=len(text) and (not pos or text[pos-len(SEP):pos]==SEP) and
                hashed([role,body])==key["version"],"native_version")
        yield key,body
        pos=end+len(SEP)
    require(pos==len(text)+len(SEP),"native_extent")
