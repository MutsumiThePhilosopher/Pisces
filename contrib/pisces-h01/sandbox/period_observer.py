"""Opt-in, owner-only view of a provider's returned API field.

No monitor transport is reachable from a model. This host projection is never
a journal consumer, action, prompt source, recovery proof or progress signal.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import stat
import time

from pisces_h01.codec import canonical, hashed, require
from pisces_h01.config import write_private
from .period_pair import ORIGINAL

DEVICE=Path("/etc/pisces-eye/device")
FORMAT="pisces.provider-display/1"
VERBATIM="pisces.provider-display/2"


def audience(path=DEVICE):
    mode=path.lstat()
    require(stat.S_ISREG(mode.st_mode) and mode.st_uid==0 and mode.st_nlink==1 and
            not mode.st_mode & 0o027 and mode.st_size in (32,33),"device_permissions")
    public=path.read_text("ascii").strip()
    require(re.fullmatch("[a-f0-9]{32}",public),"device_format")
    return hashlib.sha256(bytes.fromhex(public)).hexdigest()


def visible(value):
    """Transport bounds only. Display the exact API string, including whitespace."""
    require(type(value) is str, "display_text")
    if len(value.encode()) > 256*1024 or len(canonical(value).encode()) > 1024*1024-4096:
        return "", "size"
    return value, None


def returned(proof):
    """An empty answer can still have a complete, accounted reasoning field."""
    return bool(proof["remote_end"] is True and proof["harness_end"] is True and
            (proof["state"] == "completed" or
             proof["state"] == "rejected" and proof.get("calls") == 1 and
             proof.get("retries") == 0 and proof.get("activity_hash") and
             proof.get("usage") and (proof.get("protocol") or {}).get("tail") is not None))


class Projection:
    def __init__(self,authority):
        self.a=authority
        self.next=0
        self.last=None
        self.current=None
        self.target=getattr(authority.p,"carry",{}).get("target")
        self.enabled=bool(authority.p.real and authority.grant.purpose=="private"
                          and authority.grant.flash_paid_micro is not None and
                          getattr(authority.p,"carry",{}).get("material")==ORIGINAL and self.target)

    def write(self,request,source,proof=None):
        if not self.enabled:
            return
        try:
            a=self.a
            b=a.active
            if (not b or b.e["request"]!=request or b.e["provider"]!="deepseek"
                    or b.e["role"]!="monolith" or not b.presented):
                return
            n=a.p.used
            now=time.monotonic()
            if proof is None and now<self.next:
                return
            self.next=now+.7
            if audience()!=self.target or (a.p.path/"owner-revoked").exists():
                self.enabled=False
                return
            mask=None
            if proof is None:
                text,mask=visible("".join(source))
                if not text and not mask:
                    return
                state="partial"
            else:
                require(proof["request"]==request and proof["grant"]==a.grant.id
                        and proof["provider"]=="deepseek","display_binding")
                if not returned(proof):
                    text,state="","interrupted"
                else:
                    text,mask=visible(source)
                    state="complete" if text else "empty"
            if mask:
                state="withheld"
            item=dict(schema=VERBATIM,target=self.target,n=n,grant=a.grant.id,request=request,state=state,
                      text=text,receipt=hashed(proof) if proof else None)
            if mask:
                item["mask"]=mask
            stamp=hashed(item)
            if self.last==stamp:
                return
            name=f"owner-{n:03}"
            tmp=a.p.path/("."+name+"-"+os.urandom(8).hex())
            write_private(tmp,canonical(dict(item,proof=stamp)).encode())
            os.replace(tmp,a.p.path/name)
            self.last=stamp
        except Exception:
            # Nothing here can authorize execution, interrupt Slack or lose a receipt.
            return

    def finish(self,item,proof):
        current,self.current=self.current,None
        if not self.enabled or item.e["provider"]!="deepseek":
            return
        try:
            text=""
            if current and current[0]==item.e["request"]:
                text="".join(current[1])
                counts=(proof.get("protocol") or {}).get("counts") or {}
                if counts.get("reasoning") != len(text.encode()):
                    text=""
            self.write(item.e["request"],text,proof)
        except Exception:
            return
