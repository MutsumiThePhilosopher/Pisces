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
from .period_pair import DISPLAY

DEVICE=Path("/etc/pisces-eye/device")
FORMAT="pisces.provider-display/1"


def audience(path=DEVICE):
    mode=path.lstat()
    require(stat.S_ISREG(mode.st_mode) and mode.st_uid==0 and mode.st_nlink==1 and
            not mode.st_mode & 0o027 and mode.st_size in (32,33),"device_permissions")
    public=path.read_text("ascii").strip()
    require(re.fullmatch("[a-f0-9]{32}",public),"device_format")
    return hashlib.sha256(bytes.fromhex(public)).hexdigest()


def visible(value,terminal,*,large=False):
    """Check the intact prefix, then release at most a closed sentence at a time."""
    from monitor.readout import filtered,OWNER_BYTES
    if not value or not value.strip():
        return "",False
    checked=filtered(value,large=large)
    if not checked or len(checked.encode())>(OWNER_BYTES if large else 60000):
        return "",True
    if not terminal:
        edge=max(checked.rfind(c) for c in ("\n","。","！","？",". ","! ","? "))
        # Do not publish the final, possibly incomplete, sentence or credential.
        if edge<0:
            return "",False
        checked=checked[:edge+1].rstrip()
    return checked,False


class Projection:
    def __init__(self,authority):
        self.a=authority
        self.next=0
        self.last=None
        self.target=getattr(authority.p,"carry",{}).get("target")
        self.enabled=bool(authority.p.real and authority.grant.flash_paid_micro is not None and
                          authority.p.carry.get("material")==DISPLAY and self.target)

    def write(self,request,source,proof=None):
        if not self.enabled:
            return
        try:
            a=self.a
            b=a.active
            if not b or b.e["request"]!=request or b.e["provider"]!="deepseek" or not b.presented:
                return
            n=a.p.used
            now=time.monotonic()
            if proof is None and now<self.next:
                return
            self.next=now+.7
            if audience()!=self.target or (a.p.path/"owner-revoked").exists():
                self.enabled=False
                return
            large=a.grant.backends["deepseek"].max_output==50000
            mask=None
            if proof is None:
                text,hidden=visible("".join(source),False,large=large)
                if not text and not hidden:
                    return
                state="partial"
            else:
                if proof["state"]!="completed" or proof["request"]!=request or not proof["remote_end"]:
                    text,hidden,state="",False,"interrupted"
                else:
                    from monitor.readout import owner_text
                    text,mask=owner_text(source,large=large)
                    hidden=not text and bool(mask)
                    state="complete" if text else "empty"
            if hidden:
                state="withheld"
            item=dict(schema=FORMAT,target=self.target,n=n,grant=a.grant.id,request=request,state=state,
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
        if not self.enabled or item.e["provider"]!="deepseek":
            return
        try:
            segment=item.provider.transcripts.get(item.e["session"])
            text=""
            if segment and segment.origin==item.e["request"] and segment.messages:
                last=segment.messages[-1]
                if last.get("role")=="assistant":
                    text=last.get("reasoning_content") or ""
            self.write(item.e["request"],text,proof)
        except Exception:
            return
