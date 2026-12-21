"""One ephemeral text turn through the existing restricted Codex service.

No persistent history, steer, unscoped prompt or model-managed tools. The root
authority sends one verified v2 packet. The credential worker rechecks the
packet and receipt limits. Progress notifications never carry delta contents.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import asdict
import os
from pathlib import Path
import pwd
import subprocess
import tempfile
import time

from ... import codex_rpc as rpc, limits, native_model
from ...codec import Fault, Rejected, canonical, fields, hashed, one, parse, require
from ... import meter
from .. import capacity
from ..context import BOUNDARY, SHARED, Packet, native_request
from ..journal import digest, integer
from ..ledger import (GenerationDrain, bound_receipt, generation_drain_witness,
                      generation_release, unknown, usage)
from ..policy import Grant, MIXED
from .app_rpc import PROGRESS

LIVE="gpt-6.1-terra"
MAX=meter.OUTER_FRAME
RECEIPT=meter.INPUT_FRAME


def validate(packet,g,live):
    e=packet.envelope
    require(g.mode=="active" and g.primary=="codex" and (len(g.profiles)==1 or g.policy_version==MIXED)
            and g.purpose==("private" if live else "synthetic") and not g.steering
            and not g.auxiliary and e["role"] in ("monolith","recap","responder","notes")
            and e["grant"]==g.id and e["policy"]==g.fingerprint and
            e["model"]==(LIVE if live else native_model.SIMULATED)
            and e["mode"]=="codex_ephemeral","compat_route")
    data=native_request(packet.validate(g.profiles[0]),extended=g.native_history)
    require(len(packet.raw)<=g.profiles[0].wire_bytes and e["inactivity_ms"]%1000==0,
            "compat_frame")
    spec=g.choices("codex",e["role"])
    require(e["effort"]==spec["effort"] and e["receive"]<=spec["receive"]
            and e["inactivity_ms"]==spec["inactivity_ms"],"compat_scope")
    if e["role"]=="monolith":
        base=Path(__file__).resolve().parents[3]
        source=(base/"thinkers/continuous/shellm.md").read_text().rstrip("\n")
        require(data["system"]==SHARED+"\n\n"+BOUNDARY+"\n\n"+source, "private_prompt")
    elif e["role"] in ("responder","notes"):
        require(g.paired_dm,"unpaired")
    meta=data["messages"][-1]["content"]
    tag,raw=meta.split("\n",1)
    state=parse(raw,g.profiles[0].wire_bytes)
    require(tag=="[Pisces continuity data]" and state["schema"]=="pisces.input/2"
            and state["thread"]==e["thread"] and state["role"]==e["role"] and
            state["revision"]==e["revision"] and
            state["conditions"]==dict(effort=e["effort"],receive=e["receive"],
                    inactivity_ms=e["inactivity_ms"],owner_epoch=e["epoch"],authority="operator"),
            "compat_manifest")
    return data


def render(packet,g,live):
    block=validate(packet,g,live)
    system,text=capacity.terra(block["system"],block["messages"])
    if g.native_history:
        size=capacity.terra_size(g.profiles[0],system,text,block["max_output"])
        require(size==packet.manifest["capacity"] and size["fits"],"compat_capacity")
    return system,text


class Meter(rpc.IdleClock):
    def __init__(self, seconds, deadline, send):
        super().__init__(seconds,deadline)
        self.send=send
        self.seen=set()
        self.progress={}

    def note(self,method,data,thread,turn,output=None):
        if data.get("threadId")!=thread or data.get("turnId")!=turn:
            return
        if method in PROGRESS:
            delta=data.get("delta")
            if not isinstance(delta,str) or not delta.strip():
                return
            signature=hashed([method,thread,turn,data.get("itemId"),data.get("contentIndex"),
                              data.get("summaryIndex"),delta])
            if signature in self.seen:
                return
            self.seen.add(signature)
        prior=self.events
        super().note(method,data,thread,turn,output)
        if self.events!=prior:
            kind=PROGRESS.get(method,"output_tokens")
            amount=output if kind=="output_tokens" else self.progress.get(kind,0)+len(delta.encode())
            self.progress[kind]=amount
            self.send("progress",kind=kind,offset=amount)


class Client(rpc.Client):
    def __init__(self,proc,clock,send,wire):
        super().__init__(proc,clock)
        self.managed=True
        self.remaining=2*meter.OUTER_FRAME
        self.line_limit=meter.OUTER_FRAME
        self.send,self.wire=send,wire
        self.notified=self.complete=False
        self.items={}

    def read(self):
        if self.phase=="turn/start" and self.started==1 and not self.notified:
            # Client.call has flushed this exact turn to the ephemeral stdio process.
            self.notified=True
            self.send("present",digest=self.wire)
        while True:
            item=super().read()
            if item.get("method")=="error" and item.get("params",{}).get("willRetry"):
                self.retries+=1
                raise rpc.ProtocolError("provider_internal_retry")
            if item.get("method")=="item/completed":
                args=item["params"]
                body=args["item"]
                if body.get("id"):
                    key=(args.get("threadId"),args.get("turnId"),body["id"])
                    if key in self.items:
                        require(self.items[key]==hashed(body),"changed_item")
                        continue
                    self.items[key]=hashed(body)
            if item.get("method")=="turn/completed" and self.phase=="response":
                args=item["params"]
                if (args.get("threadId")==self.thread and args["turn"]["id"]==getattr(self,"turn",None)
                        and args["turn"]["status"]=="completed"):
                    self.complete=True
            return item

    def call(self, identity, method, **params):
        reply=super().call(identity,method,**params)
        if method=="turn/start":
            self.turn=reply["turn"]["id"]
        return reply

    def finish_idle(self,deadline):
        """Revoke this exact turn. Only harvest a raced, billed completion.

        The interrupt ACK and the app-server's local interrupted event say
        nothing about upstream billing. Never decode output or renew progress.
        """
        if (self.complete or self.started!=1 or not self.notified
                or not getattr(self,"turn",None) or self.retries or self.phase!="response"):
            return
        self.phase="interrupt"
        meter=None
        try:
            with rpc.IdleClock(1,min(deadline,int(time.monotonic()*1000)+400)):
                cancel=dict(id=5,method="turn/interrupt",
                            params=dict(threadId=self.thread,turnId=self.turn))
                self.p.stdin.write((canonical(cancel)+"\n").encode())
                self.p.stdin.flush()
                while True:
                    row=self.pending.pop(0) if self.pending else self.read()
                    method=row.get("method")
                    params=row.get("params",{})
                    if method=="error":
                        return
                    if (params.get("threadId")!=self.thread
                            or params.get("turnId",self.turn)!=self.turn):
                        continue
                    if method=="thread/tokenUsage/updated" and params.get("turnId")==self.turn:
                        current=self.token_counts(params)
                        prior=meter or self.measured or {}
                        if any(current[k]<prior.get(k,0) for k in ("in_tok","out_tok")):
                            return
                        meter=current
                    if method=="turn/completed" and params["turn"]["id"]==self.turn:
                        if (params["turn"]["status"]=="completed" and meter
                                and meter["in_tok"]>0 and meter["out_tok"]>0
                                and not params["turn"].get("error") and not self.retries):
                            self.measured=meter
                            self.complete=True
                        return
        except (rpc.ProtocolError,Rejected,OSError,KeyError,TypeError,ValueError,AttributeError):
            # Lost or malformed evidence leaves the reservation in place.
            return


def serve(data,cli,env,emit,*,live):
    """Runs only in the restricted provider unit or in a networkless test namespace."""
    fields(data,("frame","grant","envelope","manifest","block","deadline"),("idle_since",))
    require(data["frame"]=="pisces.compat/2","compat_version")
    grant=Grant.load(data["grant"])
    p=Packet(data["envelope"],canonical(data["block"]).encode(),data["manifest"])
    instructions,text=render(p,grant,live)
    e=p.envelope
    if live:
        require(os.geteuid() and pwd.getpwuid(os.geteuid()).pw_name=="ph01-codex" and
                os.environ.get("CREDENTIALS_DIRECTORY") and
                grant.until_ms>time.time_ns()//1_000_000,"compat_service")
    home=Path(env["CODEX_HOME"])
    require(not os.path.lexists(home/"config.toml") and not os.path.lexists(home/"hooks.json"),
            "unexpected_config")
    def send(op,**content):
        emit(dict(op=op,request=e["request"],epoch=e["epoch"],grant=grant.id,**content))
    clock=Meter(e["inactivity_ms"]//1000,integer(data["deadline"],1),send)
    # Both controllers and the worker share CLOCK_MONOTONIC. Route setup
    # consumes the original quiet interval, never a second full interval.
    if live or "idle_since" in data:
        clock.last=min(clock.last,integer(data.get("idle_since"),1)/1000)
    with tempfile.TemporaryDirectory() as directory:
        with subprocess.Popen([cli,*rpc.FLAGS,"--log-dir",directory],env=env,cwd=directory,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
            client=Client(proc,clock,send,hashed([instructions,text,e["model"],e["effort"]]))
            result=None
            try:
                with clock:
                    client.prepare(directory,e["model"],instructions=instructions,
                                   reflective=e["role"]=="monolith",effort=e["effort"])
                    reply=client.run(text,maximum=e["receive"],shared=e["role"]=="monolith")
                    result=dict(response=reply["response"],usage=usage(reply["usage"]),
                                state="completed",reason=None,remote_end=True)
            except (rpc.ProtocolError,Rejected) as exc:
                if str(exc)=="idle_timeout":
                    client.finish_idle(data["deadline"])
                known=client.complete or not client.started
                result=dict(response=None,reason=str(exc),state="rejected" if known else "unknown",
                            remote_end=known,usage=client.measured)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=.15 if client.phase=="interrupt" else 3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
            send("terminal",**result,effort=client.effort if client.notified else None,
                 retries=client.retries,submitted=client.started,
                 turn=hashed(client.turn) if getattr(client,"turn",None) else None)


class Ephemeral:
    version="pisces.codex.compat/2.protocol4"
    def __init__(self, grant, probe, auth):
        self.profile=grant.backends["codex"]
        self.probe,self.auth,self.grant=probe,auth,grant
        self.external=auth is not None
        self.current=None
        self.closed=False
        require(self.approved(grant),"compat_disabled")

    def approved(self, grant):
        if self.closed or self.grant!=grant or self.profile.mode!="codex_ephemeral":
            return False
        if not self.external:
            return grant.purpose=="synthetic" and self.profile.model==native_model.SIMULATED
        return (os.geteuid()==0 and self.auth["pin"]==self.profile.model==LIVE and
                grant.purpose=="private" and grant.mode=="active" and
                self.profile.provider=="codex" and (len(grant.profiles)==1 or grant.policy_version==MIXED))

    def command(self,resources,seconds,end):
        if not self.external:
            cmd=self.probe["namespace"]()
            if not os.geteuid():
                from sandbox.period_service import runtime
                if runtime():
                    cmd=cmd[cmd.index("/usr/bin/env"):]
                else:
                    require(cmd[0]=="/usr/bin/systemd-run" and "--pipe" in cmd,
                            "sealed_stub")
            cmd[-1]="--simulate-compat"
            return cmd
        route=self.auth["restricted_route"](model=True,worker_seconds=seconds,
                         window_seconds=limits.span(end,time.monotonic()))
        endpoint=resources.enter_context(route)
        return self.auth["service"]("ph01-codex","provider","native",endpoint_file=endpoint,
                worker_seconds=seconds,window_seconds=limits.span(end,time.monotonic()))

    async def run(self,packet,activity):
        e=packet.envelope
        req=e["request"]
        process=first=terminal=None
        scope=ExitStack()
        dispatched=False
        route=None
        try:
            require(self.approved(activity.gate.grant) and not self.current,"compat_authorization")
            activity.sending()
            # Avoid route setup and worker startup if the owner has already
            # drained. The actual frame write has its own final guard.
            generation_release(activity)
            block=validate(packet,self.grant,self.external)
            end=int(activity.gate.controls.deadline*1000)
            data=dict(frame="pisces.compat/2",grant=asdict(self.grant),envelope=e,
                      manifest=packet.manifest,block=block,deadline=end,
                      idle_since=getattr(activity,"idle_since",int(activity.start*1000)))
            raw=(canonical(data)+"\n").encode()
            integer(len(raw),1,MAX)
            route=asyncio.create_task(asyncio.to_thread(self.command,scope,e["inactivity_ms"]//1000,end))
            args=await asyncio.shield(route)
            activity.sending()
            generation_release(activity)
            process=await asyncio.create_subprocess_exec(*args,limit=RECEIPT,close_fds=True,
                        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
            self.current=(req,process,activity)
            if self.grant.managed_image:
                await activity.refresh_sources()
            activity.sending()
            generation_release(activity)
            dispatched=True
            process.stdin.write(raw)
            await process.stdin.drain()
            process.stdin.close()
            notices=0
            while True:
                line=await process.stdout.readline()
                if not line:
                    break
                require(line.endswith(b"\n") and not terminal and notices<100000,"bad_terminal")
                row=parse(line,RECEIPT)
                notices+=1
                require(all(row[k]==e[k] for k in ("request","epoch","grant")), "worker_binding")
                op=one(row["op"],("progress","present","terminal"))
                if op=="present":
                    await activity.present(digest(row["digest"]))
                elif op=="progress":
                    require(activity.presented,"premature_progress")
                    if activity.progress(req,row["kind"],row["offset"]) and first is None:
                        first=max(0,int((activity.gate.controls.monotonic()-activity.start)*1000))
                else:
                    terminal=fields(row,("op","request","epoch","grant","state","response","usage",
                            "reason","remote_end","effort","retries","submitted","turn"))
            require(await process.wait()==0 and terminal, "compat_lost")
            value=terminal
            state=one(value["state"],("completed","rejected","unknown"))
            require(type(value["remote_end"]) is bool and value["remote_end"]==(state!="unknown")
                    and integer(value["submitted"],0,1)==int(activity.presented),"submission_mismatch")
            if state=="completed":
                require(value["turn"] and activity.presented and value["effort"]==e["effort"]
                        and not value["retries"],"unverified_completion")
                rpc.native_reply(dict(response=value["response"]),e["receive"],
                                 shared=e["role"]=="monolith",measured=value["usage"]["out_tok"])
                if getattr(activity,"interruption",None)=="inactivity":
                    state="rejected"
                    value=dict(value,reason="idle_timeout")
            idle=(state=="rejected" and value["reason"]=="idle_timeout" and
                  value["submitted"] and value["turn"] and value["remote_end"])
            return bound_receipt(packet,state,effective=value["effort"],
                effort_basis="request_ack" if value["turn"] else "unknown",
                remote_end=value["remote_end"],activity=value["turn"],usage=usage(value["usage"]),
                reason=value["reason"],response=value["response"] if state=="completed" else None,
                first_ms=first,retries=integer(value["retries"]),calls=None,
                protocol=dict(usage_basis="ephemeral",input_kind="cold",
                              effort_field="turn/start.effort",wire_bytes=len(raw),
                              **({"tail":"idle_completed"} if idle else {}),
                              **({"capacity":packet.manifest["capacity"]} if self.profile.target else {})))
        except (Exception,asyncio.CancelledError) as exc:
            reason=str(exc) if type(exc) in (Fault,Rejected) else "compat_transport"
            if (isinstance(exc,GenerationDrain) and not dispatched
                    and generation_drain_witness(activity)):
                return bound_receipt(packet,"rejected",reason="changed_before_send",
                                     activity=None,usage=None,calls=0)
            if dispatched:
                return unknown(packet,reason)
            return bound_receipt(packet,"rejected",activity=None,usage=None,reason=reason)
        finally:
            self.current=None
            if process and process.returncode is None:
                await self.stop(process)
            if route and not route.done():
                await asyncio.gather(route,return_exceptions=True)
            await asyncio.to_thread(scope.close)

    async def stop(self,process):
        if process.returncode is None:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(),1)
            except TimeoutError:
                process.kill()
                await process.wait()
            except ProcessLookupError:
                pass

    async def interrupt(self,request):
        if self.current and self.current[0]==request:
            _,process,activity=self.current
            if getattr(activity,"interruption",None)=="inactivity":
                # The worker already enforces this same idle deadline. Keep
                # its pipe open briefly for the receipt, never for new work.
                grace=min(.75,activity.gate.controls.left()/1000)
                if grace>0:
                    try:
                        await asyncio.wait_for(process.wait(),grace)
                    except TimeoutError:
                        pass
            await self.stop(process)
            # A dead transport is not proof of a remote terminal.
            return "unknown"
        return "unsupported"

    async def close(self):
        self.closed=True
        if self.current:
            await self.stop(self.current[1])
