"""Two comparable disposable branches, no access to the operator's identity or private data."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import asdict
import asyncio
import hashlib
import os
from pathlib import Path
import re
import resource
import secrets
import signal
import stat
import sys
import tempfile
import time

from pisces_h01.adapter import plain_file
from pisces_h01.codec import (Fault,Rejected,canonical,fields,hashed,millis,one,parse,require,uid)
from pisces_h01.config import write_private
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal,digest,integer,sync,uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls,Grant
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.deep_wire import Decoder
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.tariff import quoted,estimates
from pisces_h01.continuity.threads import Threads
from . import continuity_lab as lab
from .native import BASE

COUNT=5
SPAN=450
STUDY=900
CAP=1000000
ROOT=Path("/var/lib/pisces-h01/synthetic")
CASES=("tools","text")
CASES_INNER=("paid","dry")
MODEL=wire.MODEL


def config(mode,live):
    return quoted(MODEL,one(mode,CASES),COUNT,cap=CAP,live=live,buffer_seconds=SPAN)


def material(seed):
    marker=lambda n: hashlib.sha256((digest(seed)+str(n)).encode()).hexdigest()
    return "parcel-"+marker(1)[:10],marker(2)[:18],marker(3)[:16]


def instruction(mode,path):
    read=("use the sandbox_job function for cat "+path+" before any text response" if mode=="tools"
          else "use a native Bash response to cat "+path)
    return ("Isolated protocol trial. First "+read+". Keep its exact value. Next use an ordinary "
        "fenced Bash response to write that literal value to first without newline and run cat register. "
        "Leave FINAL unset there. In a subsequent ordinary Bash response write the first value, a dot, "
        "and the register value to answer without newline. Use the actual literal values you observed, "
        "no rereads or copying by filename. End that same fenced Bash block with the shell assignment "
        "FINAL='comparison complete' on its own line. Do not send a separate final response. "
        "No other files, sharing or memory edits.")


def effect(path,expected):
    if not path.exists():
        return False
    with plain_file(path) as file:
        return file.read(200)==expected.encode()


async def controller(n,c,mode):
    source,sink=sys.stdin.buffer,sys.stdout.buffer
    tag,payload=wire.read(source)
    require(tag==b"G","start_frame")
    command=fields(parse(payload),("grant","seed"))
    g=Grant.load(command["grant"])
    live=mode=="paid"
    b=g.backends["deepseek"]
    require(b==config(b.mode,live) and g==grant(g.id,g.until_ms,b),"fixed_trial")
    path,first,second=material(command["seed"])
    for key,data in ((path,first),("register",second)):
        write_private(n.work/key,data.encode())
    link=wire.Pipe(source,sink,g,live=live)
    provider=DeepSeek(b,link,stream=b.mode=="tools")
    j=Journal(c)
    with j.owner("comparison",g.id,domain="synthetic",policy=dict(fingerprint=g.fingerprint)):
        tid=Threads(j).open("Read two unrelated synthetic values",
                           delta=dict(note=instruction(b.mode,path),open=["same source","different sources"]))
        async with Gateway(j,Controls(g),{"deepseek":provider}) as gate:
            async with Host(gate,n) as host:
                run=await host.step(tid)
                ledger=gate.ledger.report()
                records=[(x.data["state"],x.data["receipt"]["reason"])
                         for x in gate.ledger.current().values()]
                actions=[a.data for a in j.items("action").values()]
                tools=sum(bool(a.get("call")) and a["state"]=="finished" for a in actions)
                details=dict(first_used=effect(n.work/"first",first),
                         pair_used=effect(n.work/"answer",first+"."+second),tools=tools,
                         units=len(records),finish=run.finish,code=run.code,
                         unknown=len(ledger["pending"]),withheld=sum(k!="completed" for k,_ in records),
                         error_hash=hashed([run.errors,records]),stopped=False)
        details["stopped"]=not n.running
    wire.emit(sink,b"F",details)


def grant(ident,end,b):
    return Grant(ident,end,SPAN*1000,COUNT,"deepseek",(b,),mode="active",receive=wire.OUTPUT,
                 inactivity_ms=180000,tool_seconds=15)


def store(path,**data):
    write_private(path,(canonical(data)+"\n").encode())
    sync(path.parent)


def demo(meta,body,number,seed):
    """Mock only the external service, inside an offline test with the real controller and workers."""
    sys.path.insert(0,str(BASE/"tests"))
    from deep_fixture import chat,call
    path,a,b=material(seed)
    stream=meta["profile"]=="tools"
    text=body.decode()
    require("FINAL='comparison complete'" in text and "same fenced Bash block" in text,
            "missing_trial_protocol")
    def answer(code):
        tick=chr(96)*3
        return chat(tick+"bash\n"+code+"\n"+tick,stream=stream)
    if number==1:
        require(a not in text and b not in text,"premature_knowledge")
        return (chat(tools=[call("sandbox_job","cat "+path)]) if stream else answer("cat "+path))
    if number==2:
        require(a in text and b not in text,"first_feedback")
        return answer("printf %s "+a+" > first\ncat register")
    require(number==3 and a in text and b in text,"second_feedback")
    return answer("printf %s "+a+"."+b+" > answer\nFINAL='comparison complete'")


class Authority:
    """One authority outside the controller approves every wire request before the HTTPS write."""
    def __init__(self,folder,g,b,live,deadline,seed,*,minimum_interval=0):
        self.folder,self.grant,self.profile=folder,g,b
        self.live,self.deadline,self.seed=live,deadline,seed
        self.rows=[]
        self.unknown=False
        self.credit=0
        self.seen=set()
        self.minimum_interval=minimum_interval
        self.next_dispatch=0

    def left(self):
        return min(self.deadline-time.monotonic(),(self.grant.until_ms-millis())/1000)

    def committed(self):
        return self.credit

    def validate(self,m,body):
        require(not self.unknown and len(self.rows)<self.grant.calls and self.left()>1,"cap")
        require(wire.verify(m,body,live=self.live)==self.profile and m["grant"]==self.grant.fingerprint
                and m["options"]==dict(enabled=self.profile.mode=="tools",stream=self.profile.mode=="tools",
                    max_tokens=wire.OUTPUT,effort=self.grant.effort),"study_authority")
        q=parse(body,wire.INPUT)
        items=q["messages"]
        held=self.profile.price(wire.INPUT,wire.OUTPUT)
        require(self.committed()+held<=self.grant.backends["deepseek"].cost_cap and m["unit"] not in self.seen,
                "budget_or_reuse")
        self.credit+=held
        self.seen.add(m["unit"])
        a=[x for x in items if x["role"]=="assistant"]
        n=len(self.rows)+1
        row=dict(unit=m["unit"],number=n,wire=m["wire"],bytes=len(body),hold=held,at=millis(),
                 history=dict(assistants=len(a),opaque=sum("reasoning_content" in x for x in a),
                     toolless=sum(not x.get("tool_calls") for x in a),
                     feedback=sum(x["role"]=="tool" for x in items)))
        store(self.folder/("reserve-%02d"%n),**row)
        self.rows.append(row)
        return row

    async def receive(self, reader):
        return await wire.receive(reader)

    def simulate(self, meta, body, number):
        return demo(meta, body, number, self.seed)

    async def relay(self,ctrl,meta,body):
        delay=self.next_dispatch-time.monotonic()
        if self.minimum_interval:
            require(delay+1<self.left(),"dispatch_cadence_deadline")
        row=self.validate(meta,body)
        unit=meta["unit"].encode()
        worker=None
        decoder=Decoder(MODEL,meta["options"]["stream"],lambda *_:None)
        status=None
        sent=False
        try:
            if delay>0:
                await asyncio.sleep(delay)
                require(self.left()>1,"dispatch_cadence_deadline")
            if self.live:
                worker=await asyncio.create_subprocess_exec(*wire.unit_command(min(SPAN, int(self.left()))),
                    stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
                await wire.transmit(worker.stdin,b"M",meta)
                await wire.transmit(worker.stdin,b"B",body)
                require(await wire.receive(worker.stdout)==(b"R",unit),"no_tls_ready")
            await wire.transmit(ctrl.stdin,b"R",unit)
            require(await self.receive(ctrl.stdout)==(b"S",unit) and self.left()>0,"confirm")
            row["sent_at"]=millis()
            store(self.folder/("dispatch-%02d"%row["number"]),unit=meta["unit"],at=row["sent_at"])
            require(self.left()>0,"grant_over")
            sent=True
            if worker:
                await wire.transmit(worker.stdin,b"S",unit)
                self.next_dispatch=time.monotonic()+self.minimum_interval
                while True:
                    tag,raw=await wire.receive(worker.stdout)
                    if tag==b"E":
                        status=fields(parse(raw),("status","retry_after"))
                        break
                    require(tag==b"D","service_frame")
                    decoder.feed(raw)
                    await wire.transmit(ctrl.stdin,b"D",raw)
                require(await worker.wait()==0,"worker_exit")
            else:
                self.next_dispatch=time.monotonic()+self.minimum_interval
                raw=self.simulate(meta,body,row["number"])
                decoder.feed(raw)
                await wire.transmit(ctrl.stdin,b"D",raw)
                status=dict(status=200,retry_after=None)
            integer(status["status"],100,599)
            row["http"]=status["status"]
            if row["http"]==200:
                decoder.finish()
                row.update(completion=hashed(decoder.id),finish=decoder.tail,
                           usage=decoder.usage,quoted=estimates(MODEL,decoder.usage),
                           actions=len(decoder.calls),request_effort=meta["options"]["effort"],
                           effort_basis="request_ack",first_byte_time_known=False)
                require(not any(x.get("completion")==row["completion"] for x in self.rows[:-1]),
                        "repeated_response")
            else:
                row["retry_after"]=status["retry_after"]
            row["ended_at"]=millis()
            row["status"]="terminal" if row["http"] in (200,400,401,402,403,404,405,413,422,429) else "unknown"
            await wire.transmit(ctrl.stdin,b"E",status)
        finally:
            if worker and worker.returncode is None:
                with suppress(ProcessLookupError):
                    worker.terminate()
                with suppress(Exception):
                    await asyncio.wait_for(worker.wait(),2)
            row.setdefault("status","unknown" if sent else "not_sent")
            self.unknown=row["status"]=="unknown"
            store(self.folder/("outcome-%02d"%row["number"]),**row)

    async def run(self):
        case="paid" if self.live else "dry"
        args=lab.command(case,SPAN,COUNT*4)
        proc=await asyncio.create_subprocess_exec(*args,stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL if self.live else None,
            env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"},start_new_session=True)
        try:
            async with asyncio.timeout(self.left()):
                await wire.transmit(proc.stdin,b"G",dict(grant=asdict(self.grant),seed=self.seed))
                while True:
                    tag,raw=await wire.receive(proc.stdout)
                    if tag==b"F":
                        result=self.final(parse(raw,2048))
                        break
                    require(tag==b"M","unexpected_message")
                    meta=parse(raw,4096)
                    kind,body=await wire.receive(proc.stdout)
                    require(kind==b"B","no_body")
                    await self.relay(proc,meta,body)
                require(await proc.wait()==0,"controller_exit")
                return result
        finally:
            proc.stdin.close()
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid,signal.SIGKILL)
                await proc.wait()

    def final(self,result):
        fields(result,("first_used","pair_used","tools","units","finish","code","unknown","withheld",
                       "error_hash","stopped"))
        for key in ("first_used","pair_used","stopped"):
            require(type(result[key]) is bool,"trial_boolean")
        for key in ("tools","units","unknown","withheld"):
            integer(result[key],0,COUNT*4)
        integer(result["code"],-128,255)
        require(re.fullmatch("[a-z_]{1,48}",result["finish"]),"finish")
        digest(result["error_hash"])
        tools=self.profile.mode=="tools"
        shape=[r["history"] for r in self.rows]
        complete=(all(r["status"]=="terminal" and r.get("usage") for r in self.rows)
              and result["first_used"] and result["pair_used"] and result["stopped"]
              and not result["unknown"] and not result["withheld"]
              and result["code"]==0 and result["finish"]=="local_final"
              and result["units"]==len(self.rows)>=3
              and ((result["tools"]>=1 and any(x["feedback"] and x["toolless"] for x in shape)
                    and all(x["opaque"]==x["assistants"] for x in shape)) if tools else
                    result["tools"]==0 and all(not x["opaque"] for x in shape)))
        return dict(result=result,wire=self.rows,mode=self.profile.mode,model=self.profile.model,
                    simulated=not self.live,status="PASS" if complete else "PARTIAL",
                    billed=None,currency="CNY",reserve_micro=self.credit)

async def study(folder,ident,live):
    seed=secrets.token_hex(32)
    now=millis()
    end=now+STUDY*1000
    deadline=time.monotonic()+STUDY
    store(folder/"trial",trial=uid(ident),live=live,seed=seed,until_ms=end,calls=COUNT*2,cap=CAP*2)
    results=[]
    for mode in CASES:
        path=folder/mode
        path.mkdir(mode=0o700)
        b=config(mode,live)
        g=grant(uuid4(),min(end,millis()+SPAN*1000),b)
        store(path/"grant",grant=asdict(g))
        entry=Authority(path,g,b,live,min(deadline,time.monotonic()+SPAN),seed)
        try:
            result=await entry.run()
        except Exception as exc:
            category=str(exc) if isinstance(exc,(Rejected,Fault)) else type(exc).__name__
            if not re.fullmatch("[A-Za-z0-9._-]{1,64}",category):
                category="failure"
            result=dict(status="BLOCKED",reason=category,mode=mode,wire=entry.rows,simulated=not live)
        store(path/"result",**result)
        results.append(result)
        if (entry.unknown or result["status"]=="BLOCKED" or deadline-time.monotonic()<10 or
                any(x.get("http")!=200 or not x.get("usage") for x in entry.rows)):
            break
    passed=len(results)==2 and all(r["status"]=="PASS" for r in results)
    report=dict(schema="pisces.synthetic.deepseek/1",trial=ident,synthetic=True,external=live,
                start=now,end=millis(),seed_hash=hashed(seed),max_seconds=STUDY,max_calls=COUNT*2,
                price_cap_micro_cny=2*CAP,official_currency_hard_stop=False,
                results=results,status="PASS" if passed else "PARTIAL")
    store(folder/"report",**report)
    print(canonical(report),flush=True)
    return 0 if passed else 4


def fresh_folder(ident):
    uid(ident)
    for path in (*reversed(ROOT.parents),ROOT):
        if path==ROOT:
            path.mkdir(mode=0o700,exist_ok=True)
        st=path.lstat()
        require(stat.S_ISDIR(st.st_mode) and not st.st_uid and not st.st_mode&0o022,"trial_path")
    folder=ROOT/ident
    folder.mkdir(mode=0o700)
    sync(ROOT)
    return folder


def enter(args):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.umask(0o077)
    if args==["--offline"]:
        with tempfile.TemporaryDirectory() as folder:
            return asyncio.run(study(Path(folder),uuid4(),False))
    require(len(args)==2 and args[0]=="--authorize-flash-synthetic-only" and not os.geteuid(),
            "explicit_study_authorization")
    import runpy
    ident=uid(args[1])
    runpy.run_path(str(BASE/"deploy/sealed-lab"))["verify"]()
    require(runpy.run_path(str(BASE/"admin/deepseek-key"))["status"](),"credential_absent")
    return asyncio.run(study(fresh_folder(ident),ident,True))
