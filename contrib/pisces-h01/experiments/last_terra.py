"""Use a separately approved final slot of an interrupted comparison, once.

Only the terminally unused ordinal may be used. The preceding inconclusive
ordinal stays on full hold. Nothing here can create a new budget or extend it.
"""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from experiments import window_study as w,window_transport as transport
from pisces_h01 import meter
from pisces_h01.codec import canonical,hashed,public_data,require
from pisces_h01.config import private
from pisces_h01.continuity.journal import digest


def validate_seal(folder,pack):
    """Reconcile all known charges and carry the entire unmatched hold."""
    def read(name):
        return json.loads(private(folder/name).read_bytes())
    h=read("authority")
    stop=read("halt")
    require(h["pack"]==digest(pack) and h["synthetic"] is True and not h["automatic_resume"]
            and h["max_calls"]==w.COUNT==24 and h["terra"]==w.TERRA and h["flash"]==w.FLASH
            and h["until"]==h["started"]+w.WALL and not (folder/"closed").exists()
            and stop["number"]==23 and stop["lane"]=="codex" and stop["level"]=="512"
            and not stop["automatic_retry"] and h["started"]<=stop["at"]<h["until"],"predecessor")
    for prefix,count in (("settle",22),("reserve",23),("submit",23)):
        require({p.name for p in folder.glob(prefix+"-*")}==
                {f"{prefix}-{i:02}" for i in range(1,count+1)},"ordinals")
    totals=dict.fromkeys(w.ROUTE,0)
    for n,(lane,level,variant) in enumerate(list(w.order())[:-1],1):
        ticket=read(f"reserve-{n:02}")
        require(ticket["number"]==n and ticket["lane"]==lane and
                ticket["level"]==level and ticket["variant"]==variant and
                ticket["deadline"]==h["deadline"] and ticket["until"]==h["until"] and
                ticket["scope"]=="synthetic" and ticket["release"]==h["release"] and
                digest(ticket["hash"])==private(folder/f"submit-{n:02}").read_text()
                and ticket["hold"]==w.reserve(lane,totals[lane]),"ticket")
        if n==23:
            require(ticket["hold"]==stop["reserved"]==w.TERRA_HOLD and
                    totals==stop["settled"],"unknown_hold")
            totals[lane]+=ticket["hold"]
            continue
        result=read(f"settle-{n:02}")
        require(all(result[k]==v for k,v in ticket.items()) and
                result["charge"]==w.charge(lane,result,ticket["hold"]),"receipt")
        totals[lane]+=result["charge"]
    hold=w.reserve("codex",totals["codex"])
    return h,totals,hold


def unpack(raw,sha,reference):
    require(hashlib.sha256(raw).hexdigest()==digest(sha) and len(raw)<1024*1024,"changed")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        plain=f.read(16*1024*1024+1)
    require(len(plain)<=16*1024*1024,"compression")
    x=json.loads(plain)
    require(canonical(x).encode()==plain,"duplicate")
    b=x["manifest"]["capacity"]
    src=canonical(x["request"])
    public_data(src)
    require(x["lane"]=="codex" and x["tag"]==str(meter.TERRA_TARGET)
            and b["target_tokens"]==b["effective_tokens"]==meter.TERRA_TARGET
            and b["safe_total_tokens"]<=meter.TERRA_TARGET and b["fits"]
            and b["reserved_output_tokens"]==w.OUTPUT and b["input_tokens"]>400000
            and x["history_hash"]==reference["history_hash"]
            and x["envelope"]["request"]!=reference["envelope"]["request"]
            and not x["envelope"]["retry_of"] and len(set(x["labels"]))==len(x["labels"])==3
            and all(re.fullmatch("[a-z]{16}",c) and src.count(c)==1 for c in x["labels"])
            and any(p["kind"]=="image_workspace" for p in x["manifest"]["included"]),"sample")
    return x


def run(pack,sample,live=False):
    release=HERE.parents[1]
    folder=w.SYNTHETIC/("window-"+digest(pack))
    require(os.geteuid()==0 and release.parent==transport.ROOT and
            re.fullmatch("[0-9a-f]{40}",release.name) and folder.resolve()==folder,"operator")
    private(folder,directory=True)
    h,prior,hold=validate_seal(folder,pack)
    baseline=private(folder.with_suffix(".gz")).read_bytes()
    require(hashlib.sha256(baseline).hexdigest()==pack,"predecessor")
    source=w.load(baseline)[w.filename(("codex","512",0))]
    data=private(w.SYNTHETIC/("terra-"+digest(sample)+".gz")).read_bytes()
    x=unpack(data,sample,source)
    meta,_=w.evidence(x,b"")
    left=int(min(h["until"]-time.time(),h["deadline"]-time.monotonic()))
    require(left>125,"expired")
    seconds=min(405,left-20)
    packet,grant=transport.validated(x,HERE,seconds)
    require(grant.calls==1 and grant.profiles[0].target==meter.TERRA_TARGET
            and packet.envelope["receive"]==w.OUTPUT and not grant.paired_dm,"route")
    receipt=dict(meta,number=24,lane="codex",level=x["tag"],variant=0,hash=hashed(x),
                 hold=hold,until=h["until"],deadline=h["deadline"],release=release.name,
                 parent=pack,manual_sample=sample,prior_including_holds=prior,at=time.time())
    if not live:
        return dict(eligible=True,submitted=False,ordinal=24,hold=hold,prior=prior,
                    input_tokens=meta["estimated_input_tokens"],target=grant.profiles[0].target)
    require(not os.path.lexists(folder/"submit-24") and
            not os.path.lexists(folder/"final-24"),"spent")
    # All parallel contenders must win the same exclusive reservation.
    w.store(folder,"reserve-24",receipt)
    start=time.monotonic()
    result=None
    try:
        require(time.time()+seconds<h["until"] and start+seconds<h["deadline"],"expired")
        with (folder/"submit-24").open("x") as f:
            f.write(receipt["hash"])
            f.flush()
            os.fsync(f.fileno())
        d=os.open(folder,os.O_DIRECTORY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
        async def one():
            return await asyncio.wait_for(transport.terra(HERE,packet,grant),seconds)
        result=asyncio.run(one())
        require(result.get("status")=="terminal","unverified_transport")
        charge=w.charge("codex",result,hold)
    except Exception as exc:
        w.store(folder,"final-24",dict(status="unknown",prior=prior,hold=hold,retry=False,
                    at=time.time(),diagnostic=w.problem(exc,result)))
        raise
    w.summarize(result,x)
    receipt.update(result,charge=charge,wall_ms=int((time.monotonic()-start)*1000),finished=time.time())
    receipt["retained"]=False
    w.store(folder,"settle-24",receipt)
    success=bool(receipt["literal_final"] and receipt["ordered"] and
                 400000<receipt["usage"]["in_tok"]<=meter.TERRA_TARGET-w.OUTPUT
                 and receipt["finished"]<=h["until"] and time.monotonic()<=h["deadline"])
    final=dict(status="pass" if success else "unconfirmed",observed=receipt["usage"]["in_tok"],
               total_terra_including_hold=prior["codex"]+charge,total_flash=prior["deepseek"],
               attempted=24,unconfirmed=23,prior_hold=w.TERRA_HOLD,retry=False,
               executed_outputs=0,posted=0,at=time.time())
    w.store(folder,"final-24",final)
    return final


if __name__=="__main__":
    os.umask(0o077)
    try:
        require(len(sys.argv)==4 and sys.argv[1] in ("--inspect","--allow-last-terra"),"arguments")
        print(canonical(run(*sys.argv[2:],live=sys.argv[1]=="--allow-last-terra")))
    except Exception as error:
        print(canonical(dict(status="blocked",kind=type(error).__name__,
                     code=str(error) if re.fullmatch("[a-z_]{1,42}",str(error)) else "withheld")))
        sys.exit(4)
