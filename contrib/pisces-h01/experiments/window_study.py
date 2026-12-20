"""One foreground study of immutable pre-rendered synthetic inputs.

Offline packing and verification do not obtain credentials. A paid run
needs an explicit root invocation with the approved pack digest. Nothing
in the pack chooses an endpoint, credential, executable, or output path.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from pisces_h01.codec import canonical,hashed,public_data,require
from pisces_h01.continuity.capacity import counter,flash_size,terra_size
from pisces_h01.continuity.journal import digest,integer
from pisces_h01.continuity.ledger import usage
from pisces_h01.continuity.policy import Grant,TERRA_HOLD
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01 import codex_rpc

SYNTHETIC=Path("/var/lib/pisces-h01/synthetic")
HELPER=HERE/"experiments/window_transport.py"
ROUTE=("deepseek","codex")
STEPS=("baseline","tied","16","64","128","256","512")
COUNT=24
TERRA=6_000_000
FLASH=10_000_000
WALL=3600
OUTPUT=4096
PAY="--allow-once-synthetic"
ENV={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}


def order():
    for tag in STEPS:
        for lane in ROUTE:
            for idx in range(1 if tag in STEPS[:2] else 2):
                yield lane,tag,idx


def filename(step):
    return "-".join(map(str,step))+".json"


def load(raw):
    require(len(raw)<4*1024*1024,"compression")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        data=stream.read(64*1024*1024+1)
    require(len(data)<=64*1024*1024,"expansion")
    inputs=json.loads(data)
    require(set(inputs)=={filename(s) for s in order()} and len(inputs)==COUNT,"sample_count")
    unique=set()
    previous={}
    histories=set()
    for lane,tag,idx in order():
        x=inputs[filename((lane,tag,idx))]
        e=x["envelope"]
        require(lane==x["lane"]==e["provider"] and tag==x["tag"] and e["role"]=="monolith"
                and e["effort"]=="max" and e["receive"]==OUTPUT and not e["retry_of"]
                and e["request"] not in unique and x["manifest"]["domains"]==["synthetic"]
                and x["grant"]["purpose"]=="synthetic" and not x["grant"]["paired_dm"]
                and not x["grant"]["web_reads"],"sample_scope")
        unique.add(e["request"])
        histories.add(digest(x["history_hash"]))
        public_data(canonical(x["request"]))
        if tag in STEPS[:2]:
            require(not x["labels"] and not x["grant"]["scheduling"].get("image_cognition"),"old_tie")
        else:
            labels=x["labels"]
            require(len(labels)==len(set(labels))==3 and
                    all(re.fullmatch("[a-z]{16}",code) and canonical(x["request"]).count(code)==1
                        for code in labels) and x["grant"]["scheduling"]["image_cognition"]
                    and any(item["kind"]=="image_workspace" for item in x["manifest"]["included"]),
                    "synthetic_anchors")
            if idx:
                require(previous[lane]==(labels,x["text_hash"],e["session"]),"paired_input")
            previous[lane]=(labels,x["text_hash"],e["session"])
    require(len(histories)==1,"history")
    return inputs


def pack(output,dirs):
    samples={}
    for d in dirs:
        for path in Path(d).glob("*.json"):
            require(path.name not in samples,"duplicate")
            samples[path.name]=json.loads(path.read_bytes())
    raw=gzip.compress(canonical(samples).encode(),compresslevel=6,mtime=0)
    load(raw)
    with Path(output).open("xb") as f:
        f.write(raw)
    return dict(samples=len(samples),bytes=len(raw),approved_hash=hashlib.sha256(raw).hexdigest())


def reserve(lane,spent,*,live=False):
    require(lane in ROUTE,"lane")
    profile=companion(1,"synthetic",money=True,extended=True,target=524288,live=live)
    hold=TERRA_HOLD if lane=="codex" else profile.price(profile.max_input,OUTPUT)
    require(integer(spent)+hold<=(TERRA if lane=="codex" else FLASH),"budget")
    return hold


def charge(lane,record,hold):
    require(lane in ROUTE and hold==reserve(lane,0),"hold")
    u=usage(record["usage"])
    require(record["status"]=="terminal" and record["retries"]==0 and
            record["model"]==("deepseek-flash" if lane=="deepseek" else "gpt-6.1-terra")
            and u and integer(u["in_tok"],1) and integer(u["out_tok"],1,OUTPUT),"unmetered")
    amount=u["in_tok"]+u["out_tok"]
    if lane=="deepseek":
        p=companion(1,"synthetic",money=True,extended=True,target=524288)
        require(u["in_tok"]<=p.max_input and "cached" in u and "uncached" in u,"cache_counts")
        amount=p.price(u["in_tok"],u["out_tok"],u.get("cached",0))
    return integer(amount,1,hold)


def common(a,b):
    lo,hi=0,min(len(a),len(b))
    while lo<hi:
        mid=(lo+hi+1)//2
        if a[:mid]==b[:mid]:
            lo=mid
        else:
            hi=mid-1
    return lo


def evidence(x,previous):
    req=x["request"]
    p=Grant.load(x["grant"]).profiles[0] if x["tag"] not in STEPS[:2] else None
    if x["lane"]=="codex":
        system,text=req["instructions"],req["text"]
        raw=(system+"\n"+canonical(codex_rpc.TEXT_SCHEMA)+"\n"+text).encode()
        messages=len(json.loads(text))
        used=counter("codex").terra(system,text,codex_rpc.TEXT_SCHEMA)[0]
        size=terra_size(p,system,text,OUTPUT) if p else None
    else:
        raw=(canonical(req["tools"])+"\n"+canonical(req["messages"])).encode()
        messages=len(req["messages"])
        used=counter("deepseek").flash(req)[0]
        size=flash_size(p,req) if p else None
    require(not size or size["fits"],"request_window")
    return dict(request_hash=hashed(req),manifest_hash=hashed(x["manifest"]),scope="synthetic",
                role="monolith",effort="max",output_reserve=OUTPUT,
                estimated_input_tokens=used,logical_bytes=len(raw),history_message_count=messages,
                context=size,native_bytes=x["manifest"]["bytes"],prior_bytes=len(previous),
                stable_prefix_bytes=common(previous,raw),cache_retention=None,
                profile_version=x["manifest"].get("prompt_version"),omitted=x["manifest"]["omitted"]),raw


def store(folder,name,value):
    with (folder/name).open("x",encoding="utf-8") as f:
        f.write(canonical(value)+"\n")
        f.flush()
        os.fsync(f.fileno())
    d=os.open(folder,os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def child(payload,paid):
    call=subprocess.run([sys.executable,"-ISB",str(HELPER),"--reserved" if paid else "--inspect"],
              env=ENV,cwd="/",input=canonical(payload).encode(),stdout=subprocess.PIPE,
              stderr=subprocess.DEVNULL,timeout=payload["seconds"]+10)
    require(not call.returncode and len(call.stdout)<4*1024*1024,"unverified_transport")
    return json.loads(call.stdout)


def problem(exc,result):
    from experiments.window_transport import CATEGORIES
    if isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)):
        return dict(category="time_limit")
    if type(result) is dict and result.get("status")=="unknown":
        name=result.get("category")
        return dict(category=name if type(name) is str and name in CATEGORIES else "unknown",
              **{k:result[k] for k in ("presented","terminal","measured") if type(result.get(k)) is bool})
    return dict(category="unverified_usage" if result is not None else "transport")


def summarize(result,x):
    text=result.pop("response") or ""
    try:
        public_data(text)
        body=text
    except Exception:
        body=None
    codes=x["labels"]
    if codes:
        found=[text.count(code)==1 for code in codes]
        regex=r"\s*"+chr(96)*3+r"bash\s*\nFINAL=(['\"]?)"+" ".join(codes)+r"\1\s*\n"+chr(96)*3+r"\s*"
        result.update(present=found,ordered=all(found) and all(
                      text.index(a)<text.index(b) for a,b in zip(codes,codes[1:])),
                      literal_final=bool(re.fullmatch(regex,text)))
    result.update(explicit_bytes=len(text.encode()),explicit_hash=hashed(text),
                  memory_reference=bool(re.search(r"recall|mem |memories|memory|回忆|记忆",text,re.I)),
                  ended=bool(re.search(r"\bFINAL(?:_FILE)?=",text)),retained=body is not None)
    return body


def run(raw,expected,*,paid,old_checkout=""):
    require(hashlib.sha256(raw).hexdigest()==digest(expected),"pack_changed")
    inputs=load(raw)
    release=HERE.parents[1].name
    folder=SYNTHETIC/("window-"+expected)
    if paid:
        require(not os.geteuid() and HERE.parents[1].parent==Path("/opt/pisces-h01/releases")
                and re.fullmatch("[0-9a-f]{40}",release) and SYNTHETIC.resolve()==SYNTHETIC
                and SYNTHETIC.stat().st_uid==0 and not SYNTHETIC.stat().st_mode&0o022,
                "operator")
        folder.mkdir(mode=0o700)
    began=time.time()
    until=began+WALL
    deadline=time.monotonic()+WALL
    header=dict(release=release,synthetic=True,automatic_resume=False,pack=expected,
                until=until,deadline=deadline,started=began,terra=TERRA,flash=FLASH,max_calls=COUNT)
    if paid:
        store(folder,"authority",header)
    totals=dict.fromkeys(ROUTE,0)
    previous={}
    rows=[]
    for n,step in enumerate(order(),1):
        lane,tag,idx=step
        x=inputs[filename(step)]
        meta,content=evidence(x,previous.get(lane,b""))
        previous[lane]=content
        hold=reserve(lane,totals[lane],live=paid)
        rec=dict(meta,number=n,lane=lane,level=tag,variant=idx,hash=hashed(x),hold=hold,
                 until=until,deadline=deadline,release=release,at=time.time())
        remaining=int(min(until-time.time(),deadline-time.monotonic()))
        require(n<=COUNT and remaining>120,"study_expired")
        payload=dict(seconds=min(405,remaining-20),digest=expected,number=n,
                     old_checkout=old_checkout,sample=x)
        if paid:
            store(folder,"reserve-%02d"%n,rec)
        start=time.monotonic()
        result=None
        try:
            result=child(payload,paid)
            require(result.get("status")!="unknown","unverified_transport")
            if paid:
                rec["charge"]=charge(lane,result,hold)
        except Exception as exc:
            if paid:
                store(folder,"halt",dict(number=n,lane=lane,level=tag,
                      kind=type(exc).__name__,reserved=hold,settled=totals,
                      automatic_retry=False,at=time.time(),diagnostic=problem(exc,result)))
            raise
        if not paid:
            require(result==dict(status="checked",hash=rec["hash"]),"preflight")
            rows.append(hold)
            continue
        rec["wall_ms"]=int((time.monotonic()-start)*1000)
        totals[lane]+=rec["charge"]
        retained=summarize(result,x)
        rec.update(result,finished=time.time())
        store(folder,"settle-%02d"%n,rec)
        if retained is not None:
            store(folder,"explicit-%02d"%n,dict(output=retained))
        rows.append(n)
    report=dict(status="settled" if paid else "inspected",count=len(rows),totals=totals,
                started=began,ended=time.time(),synthetic=True,executed_outputs=0,posted=0)
    if paid:
        store(folder,"closed",report)
    return report


def cli(args):
    os.umask(0o077)
    if len(args)>=3 and args[0]=="--pack":
        return pack(args[1],args[2:])
    require(len(args) in (3,4) and args[0] in (PAY,"--inspect") and
            (len(args)==3 or args[0]=="--inspect"),"arguments")
    path=Path(args[1])
    require(path.is_file() and path.stat().st_size<4*1024*1024,"size")
    return run(path.read_bytes(),args[2],paid=args[0]==PAY,old_checkout=args[3] if len(args)==4 else "")


if __name__=="__main__":
    try:
        print(canonical(cli(sys.argv[1:])))
    except Exception as error:
        print(canonical(dict(status="closed_or_blocked",category=type(error).__name__,
              cause=str(error) if re.fullmatch("[a-z_]{1,46}",str(error)) else "withheld")))
        sys.exit(4)
