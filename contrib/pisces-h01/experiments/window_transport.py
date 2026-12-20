"""Isolated transport for a previously approved, immutable synthetic packet.

No model program is executed. This process receives no HOME, identity or
Slack connection. It uses only the existing one-use provider units.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys
import time

OLD="9803ba2b48d782dc8e24b2be7653f30b94901a8b"
HERE=Path(__file__).resolve().parents[1]
ROOT=Path("/opt/pisces-h01/releases")


# Only these coarse diagnostic codes may cross into the study evidence.
# An arbitrary service error string must never be copied to a halt record.
CATEGORIES=frozenset(("context_limit","quota","auth","access","model","schema",
    "network","configuration","provider","provider_internal_retry","output_limit",
    "reply_rejected","idle_timeout","compat_transport","compat_lost","transport",
    "time_limit","unknown"))


def rejection(receipt,presented):
    reason=receipt.reason if receipt.reason in CATEGORIES else "unknown"
    return dict(status="unknown",category=reason,presented=bool(presented),
                terminal=bool(receipt.remote_end and receipt.harness_end),
                measured=bool(receipt.usage))


def checked(ok):
    if not ok:
        raise ValueError("study scope")


def validated(sample,root,seconds):
    from pisces_h01.codec import canonical,hashed,millis
    from pisces_h01.continuity.context import Packet
    from pisces_h01.continuity.policy import Grant
    from pisces_h01.continuity.providers import compat
    from pisces_h01.continuity.providers.deepseek import DeepSeek
    grant=Grant.load(sample["grant"])
    p=Packet(sample["envelope"],canonical(sample["block"]).encode(),sample["manifest"])
    e=p.envelope
    checked(grant.purpose=="synthetic" and grant.primary==sample["lane"] and len(grant.profiles)==1
            and not grant.paired_dm and not grant.web_reads and not grant.steering and not grant.auxiliary
            and grant.profiles[0].domains==("synthetic",) and p.manifest["domains"]==["synthetic"]
            and e["effort"]=="max" and e["role"]=="monolith" and e["receive"]==4096
            and e["inactivity_ms"]==300000 and e["policy"]==grant.fingerprint
            and e["grant"]==grant.id and p.manifest["included"] and not p.manifest["read_test"])
    data=p.validate(grant.profiles[0])
    original=sample["request"]
    if sample["lane"]=="deepseek":
        # The worker gets a cold, context-only tools request. No native
        # assistant history, prior model reasoning, or executable result.
        class Offline:
            external=False
        a=DeepSeek(grant.profiles[0],Offline())
        outgoing=a.select(p,data)[3]
        checked(canonical(original).encode()==outgoing and original["stream"]
                and [m["role"] for m in original["messages"]]==["system","user"])
        return outgoing,grant
    checked(sample["lane"]=="codex")
    old=compat.render(p,grant,False)
    checked(old==(original["instructions"],original["text"]))
    # "private" denotes the credentialed ephemeral transport on this
    # release. The only permitted source domain is still synthetic. The
    # already-rendered input and source manifest must be byte-identical.
    profile=replace(grant.profiles[0],model=compat.LIVE,roles=("monolith",),limit=1)
    duration=seconds*1000
    # The one-use adapter reads the election already made by the isolated
    # controller. It has no standing grant to open another cognitive cycle.
    scheduling=grant.scheduling
    if getattr(scheduling,"image_cognition",False):
        scheduling=replace(scheduling,image_cognition=False)
    auth=replace(grant,until_ms=millis()+duration,duration_ms=duration,calls=1,
                 purpose="private",profiles=(profile,),rounds=1,scheduling=scheduling)
    sealed=Packet(dict(e,model=compat.LIVE,policy=auth.fingerprint),p.raw,p.manifest)
    checked(compat.render(sealed,auth,True)==old)
    return sealed,auth


class Submission:
    """Scope and presentation receipt for one frozen request. No live authority."""
    def __init__(self,packet,grant):
        from pisces_h01.continuity.policy import Controls
        self.gate=self
        self.packet,self.grant=packet,grant
        self.controls=Controls(grant)
        self.start=time.monotonic()
        self.presented=False

    def sending(self):
        self.controls.check("monolith")
        checked(not self.presented)
        return self.packet.validate(self.grant.profiles[0])

    async def present(self,proof):
        from pisces_h01.codec import hashed
        from pisces_h01.continuity.providers.compat import render
        checked(not self.presented)
        instructions,text=render(self.packet,self.grant,True)
        checked(proof==hashed([instructions,text,self.packet.envelope["model"],"max"]))
        self.presented=True

    def progress(self,request,kind,offset):
        checked(self.presented and request==self.packet.envelope["request"])
        return True


async def terra(root,packet,grant):
    from pisces_h01.continuity.providers.compat import Ephemeral
    probe=runpy.run_path(str(root/"deploy/chatgpt-probe"))
    auth=runpy.run_path(str(root/"deploy/chatgpt-session"))["authorized"](probe)
    activity=Submission(packet,grant)
    relay=Ephemeral(grant,probe,auth)
    try:
        receipt=await relay.run(packet,activity)
        if not (receipt.state=="completed" and receipt.remote_end and receipt.harness_end
                and receipt.effort=="max" and receipt.retries==0 and activity.presented):
            return rejection(receipt,activity.presented)
        return dict(model=receipt.model,usage=receipt.usage,status="terminal",first_ms=receipt.first_ms,
                    response=receipt.response,tools=[],retries=0,wire_bytes=receipt.protocol["wire_bytes"])
    finally:
        await relay.close()


async def flash(root,sample,body,grant,seconds):
    from pisces_h01.continuity.providers import secure_http as wire
    from pisces_h01.continuity.providers.deep_wire import Decoder
    from pisces_h01.continuity.providers.tariff import catalog
    from datetime import datetime,timezone
    from pisces_h01.continuity.ledger import usage
    catalog(today=datetime.now(timezone.utc).date())
    unit=sample["envelope"]["request"]
    opts=dict(stream=True,enabled=True,effort="max",max_tokens=4096)
    meta=dict(unit=unit,wire=hashlib.sha256(body).hexdigest(),options=opts,
              grant=grant.fingerprint,profile="tools")
    target=getattr(grant.profiles[0],"target",None)
    if target:
        meta.update(profile=wire.PAIRED_STANDARD,context_target_tokens=target)
    profile=wire.verify(meta,body,live=True)
    checked(profile.model==grant.profiles[0].model and profile.max_output==4096)
    start=time.monotonic()
    worker=await asyncio.create_subprocess_exec(*wire.unit_command(seconds),
              stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
              stderr=asyncio.subprocess.DEVNULL,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
    try:
        decoder=Decoder(wire.MODEL,True,lambda *_:None)
        await wire.transmit(worker.stdin,b"M",meta)
        await wire.transmit(worker.stdin,b"N" if target else b"B",body)
        checked(await wire.receive(worker.stdout)==(b"R",unit.encode()))
        checked(time.monotonic()-start<seconds-1)
        await wire.transmit(worker.stdin,b"S",unit.encode())
        first=None
        while True:
            tag,chunk=await wire.receive(worker.stdout)
            if tag==b"E":
                checked(json.loads(chunk)["status"]==200 and await worker.wait()==0)
                break
            checked(tag==b"D")
            if first is None:
                first=int((time.monotonic()-start)*1000)
            decoder.feed(chunk)
        decoder.finish()
        measured=usage(decoder.usage)
        # Retain explicit output only. Neither the vendor's private field
        # nor unexecuted tool arguments are passed to a different model.
        text="".join(decoder.parts["content"])
        names=[]
        valid=False
        try:
            _,tools=decoder.accepted(True)
            names=[t["name"] for t in tools]
            valid=True
        except Exception:
            pass
        return dict(model=wire.MODEL,usage=measured,status="terminal",first_ms=first,
                    response=text,tools=names,accepted=valid,finish=decoder.tail,
                    retries=0,wire_bytes=len(body))
    finally:
        if worker.returncode is None:
            worker.kill()
            await worker.wait()


async def execute(args):
    checked(args in (["--inspect"],["--reserved"]))
    paid=args[0]=="--reserved"
    a=json.loads(sys.stdin.buffer.read(32*1024*1024))
    sample=a["sample"]
    original=sample["tag"]=="baseline"
    seconds=a["seconds"]
    checked(type(seconds) is int and 1<=seconds<=405)
    root=(ROOT/OLD/"contrib/pisces-h01") if original else HERE
    if not paid and original and not root.exists():
        root=Path(a["old_checkout"]).resolve()
    checked(root.is_dir())
    sys.path.insert(0,str(root))
    from pisces_h01.codec import hashed
    # Only the frozen provider frame is dispatched. Reading the prebuilt
    # local election in the carrier does not install a second scheduler.
    packet,grant=validated(sample,root,seconds)
    if not paid:
        if sample["lane"]=="deepseek":
            from pisces_h01.continuity.providers import secure_http as wire
            meta=dict(unit=sample["envelope"]["request"],wire=hashlib.sha256(packet).hexdigest(),
                    options=dict(stream=True,enabled=True,effort="max",max_tokens=4096),
                    grant=grant.fingerprint,profile="tools")
            target=getattr(grant.profiles[0],"target",None)
            if target:
                meta.update(profile=wire.PAIRED_STANDARD,context_target_tokens=target)
            wire.verify(meta,packet,live=False)
        return dict(status="checked",hash=hashed(sample))
    checked(os.geteuid()==0 and HERE.parents[1].parent==ROOT and root.resolve()==root
            and re.fullmatch("[a-f0-9]{64}",a["digest"]) and not a["old_checkout"]
            and type(a["number"]) is int and 1<=a["number"]<=24)
    # A reservation must already exist. Spending it twice fails before the
    # provider unit is created, including after process loss or a retry.
    folder=Path("/var/lib/pisces-h01/synthetic")/("window-"+a["digest"])
    checked(folder.resolve()==folder and folder.stat().st_uid==0 and not folder.stat().st_mode&0o077)
    reserve=folder/("reserve-%02d"%a["number"])
    record=json.loads(reserve.read_bytes())
    authority=json.loads((folder/"authority").read_bytes())
    checked(authority["pack"]==a["digest"] and authority["max_calls"]==24
            and authority["synthetic"] is True and record["scope"]=="synthetic"
            and authority["release"]==record["release"] and record["number"]==a["number"]
            and record["lane"]==sample["lane"] and record["level"]==sample["tag"]
            and authority["until"]==record["until"] and authority["deadline"]==record["deadline"]
            and not any((folder/p).exists() for p in ("closed","halt"))
            and (a["number"]==1 or (folder/("settle-%02d"%(a["number"]-1))).is_file()))
    checked(record["hash"]==hashed(sample) and record["release"]==HERE.parents[1].name
            and time.time()+seconds<=record["until"] and time.monotonic()+seconds<=record["deadline"])
    with (folder/("submit-%02d"%a["number"])).open("x") as f:
        f.write(hashed(sample))
        f.flush()
        os.fsync(f.fileno())
    d=os.open(folder,os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)
    if sample["lane"]=="codex":
        return await asyncio.wait_for(terra(root,packet,grant),seconds)
    return await asyncio.wait_for(flash(root,sample,packet,grant,seconds),seconds)


if __name__=="__main__":
    try:
        print(json.dumps(asyncio.run(execute(sys.argv[1:])),separators=(",",":")))
    except Exception as error:
        print(json.dumps(dict(status="unknown",category=type(error).__name__)))
        sys.exit(4)
