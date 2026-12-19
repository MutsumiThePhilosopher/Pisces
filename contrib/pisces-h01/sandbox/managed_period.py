"""One foreground grant. v1 guard -> v2 sealed HOME -> immutable successor.

Path choices are fixed by the operator. Only synthetic slots may be advanced
by this entry point. The old reader and the original budgets stay available.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import tempfile


from pisces_h01 import limits, native_model
from pisces_h01.codec import canonical, hashed, millis, one, parse, require, uid
from pisces_h01.config import private, write_private
from pisces_h01.continuity.journal import integer, uuid4
from pisces_h01.continuity.policy import Backend, Grant
from pisces_h01.continuity.providers.codex_session import Codex
from . import connected, managed_slots, sealed, vault
from .native import BASE
from .period_channel import Port, Authority

HANDOVER="pisces.handover/2"
PROGRAM="/repo/contrib/pisces-h01/deploy/pisces-continuity"


def save(folder, name, data):
    write_private(folder/name,canonical(data).encode())
    vault.sync_dir(folder)


def read(path, cap=65536):
    f=private(path)
    require(f.stat().st_size<=cap,"period_size")
    return parse(f.read_bytes(),cap)


def home_of(guard):
    return Path("/tmp")/("h01-"+guard["instance"])


def environment(guard):
    return dict(sealed.BASE_ENV,HOME=str(home_of(guard)),TMPDIR="/tmp")


def sealed_args(folder, origin, guard, mode, *, pipe=None, channels=()):
    home=home_of(guard)
    require(folder==folder.resolve(strict=True) and folder.is_dir() and
            folder.stat().st_uid==(os.geteuid() or 65534) and not folder.stat().st_mode&0o077,
            "stage_boundary")
    worker=mode=="compute"
    require(worker==(pipe is not None)==bool(channels),"worker_isolation")
    checkpoint=None if worker else origin/"checkpoints"
    initial=sealed.controller(home,"local-resume",channels if worker else None,
                              checkpoints=checkpoint,save=mode=="save")
    i=initial.index(str(home))
    require(initial[i-1]=="--bind" and initial[i+1]==str(home),"fixed_mount")
    initial[i]=str(folder)
    if mode=="save":
        return initial
    suffix=[PROGRAM,"--controller",one(mode,("audit","restore","compute"))]
    if worker:
        suffix.extend(str(v) for v in (pipe,*channels))
    return [*initial[:initial.index(str(sealed.PROGRAM))],*suffix]


def provision(path):
    path.mkdir(mode=0o700)
    if not os.geteuid():
        os.chown(path,65534,65534)


def execute(folder,base,guard,mode,**data):
    p=subprocess.run(sealed_args(folder,base,guard,mode),env=environment(guard),
             input=canonical(dict(data,guard=guard)).encode(),stdout=subprocess.PIPE,timeout=120)
    require(not p.returncode,"sealed_"+mode)
    return parse(p.stdout,65536) if p.stdout else {}


def check(base,guard):
    personal=os.path.lexists(base.parent/(base.name+".interval"))
    seq=vault.generation(base/"checkpoints",vault.WAKE_CHECKPOINTS if personal else vault.MAX_CHECKPOINTS)
    require(seq>0,"no_checkpoint")
    with tempfile.TemporaryDirectory(prefix="h01-audit-",dir="/tmp") as scratch:
        target=Path(scratch)/"image"
        provision(target)
        result=execute(target,base,guard,"audit",generation=seq,personal=personal)
    require(result["guard_digest"]==hashed(guard) and result["generation"]==seq
            and not result["new_calls"] and not result["new_effects"] and
            not result["automatic_resume"],"preflight_failed")
    result["personal"]=personal
    return result


class ModelStub:
    """A real App Server stdio client against an isolated synthetic model only."""
    external=False
    cwd="/tmp"

    def __init__(self,probe):
        self.probe=probe

    async def start(self,flags,limit):
        cmd=self.probe["namespace"]()
        if not os.geteuid():
            # The enclosing private transient unit already imposes the cgroup controls.
            cmd=cmd[cmd.index("/usr/bin/env"):]
        cmd[-2:]=["/repo/contrib/pisces-h01/tests/offline-app","--period-fixture",*flags]
        return await asyncio.create_subprocess_exec(*cmd,env=sealed.BASE_ENV,limit=limit,
              stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
              stderr=asyncio.subprocess.DEVNULL)

    async def close(self):
        pass


class Window:
    """Synthetic exercise of the complete life cycle under the original writer lock."""
    def __init__(self, admission, *, compat=False):
        self.compat=compat
        self.admission=admission
        self.p=self.grant=None

    def configure(self,p):
        require(not p.real and p.info["profile"]==native_model.SIMULATED and
                not os.path.lexists(p.control) and self.admission["generation"]==p.seq and
                p.seq<vault.MAX_CHECKPOINTS and self.admission["ready"] and
                not self.admission["personal"] and self.p is None,"ineligible_transition")
        self.p=p
        ctrl=p.controls
        p.requests=min(p.requests,native_model.CALLS)
        p.limit=1
        duration=min(native_model.SECONDS,ctrl.shared_seconds)
        p.until=min(p.started+duration,p.until)
        p.deadline=min(p.deadline,p.elapsed()+duration)
        period=uuid4()
        p.path=p.base/("v2-"+period)
        p.closed=p.path/"grant"
        p.control=p.base/"continuity-control"
        self.stage=p.path/"stage"
        b=Backend("codex",native_model.SIMULATED,"codex_ephemeral",p.requests,("synthetic",),
                  roles=("monolith","recap"),max_output=max(ctrl.max_output,ctrl.shared_max_output))
        self.grant=Grant(period,(p.until-limits.COMMIT_SECONDS)*1000,
                 (duration-limits.COMMIT_SECONDS)*1000,p.requests,"codex",(b,),mode="active",
                 policy_version="compat.2" if self.compat else "v1",
                 receive=ctrl.shared_max_output,ordinary_receive=ctrl.max_output,
                 effort=ctrl.autonomous_effort,ordinary_effort=ctrl.ordinary_effort,
                 inactivity_ms=ctrl.shared_timeout*1000,rounds=p.limit,rest_ms=p.rest*1000)
        require(p.left()>limits.COMMIT_SECONDS+30 and not any(os.path.lexists(p.control/k)
                for k in ("stop","pause","drain")),"operator_stop")

    async def exchange(self,probe):
        p=self.p
        g=self.grant
        env=environment(p.info)
        require(p.active and not p.cause() and g.calls==p.requests,"no_authority")
        init=execute(self.stage,p.base,p.info,"restore",generation=p.seq,personal=False,
              state=self.admission["continuity_digest"],root=self.admission["root"],
              prefix=self.admission["prefix"])
        require(init["epoch"]==self.admission["epoch"],"epoch_mismatch")
        mounts=sealed.untrusted_mounts(self.stage,init["root"])
        with ExitStack() as stack:
            pool=managed_slots.Pool(stack,mounts,g.calls,logical_home=home_of(p.info))
            server,client=socket.socketpair()
            stack.enter_context(server)
            with client:
                fd=client.fileno()
                cmd=sealed_args(self.stage,p.base,p.info,"compute",pipe=fd,channels=pool.fds)
                proc=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                                      pass_fds=(fd,*pool.fds))
            stack.callback(sealed.stop,proc)
            port=await Port.connect(server)
            from pisces_h01.continuity.providers.compat import Ephemeral
            provider=Ephemeral(g,probe,None) if self.compat else Codex(g.profiles[0],ModelStub(probe))
            boss=Authority(p,port,g,provider,self.admission)
            following=asyncio.create_task(asyncio.to_thread(pool.run,proc,p.deadline-30))
            stream=None
            try:
                await port.send("launch",admission=self.admission,guard=p.info,grant=asdict(g))
                stream=asyncio.create_task(boss.serve())
                done,_=await asyncio.wait([following,stream],timeout=p.left()-20,
                                          return_when=asyncio.FIRST_COMPLETED)
                require(done,"owner_deadline")
                if following in done:
                    require(following.result()==0,"worker_exit")
                report=await asyncio.wait_for(stream,10)
                require(await asyncio.wait_for(asyncio.shield(following),15)==0,"worker_exit")
                require(report["epoch"]==init["epoch"]+1 and report["root"]==init["root"] and
                        report["report"]["used"]==p.used and report["summary"]["phase"]==boss.phase,
                        "mirror_reconciliation")
                return report
            finally:
                if stream and not stream.done():
                    stream.cancel()
                if proc.poll() is None:
                    sealed.stop(proc)
                await asyncio.gather(following,*([stream] if stream else []),return_exceptions=True)
                await port.close()

    def launch(self,auth,probe,report):
        require(auth is None and self.p.active and not self.p.real and
                not os.path.lexists(self.stage),"offline_only")
        provision(self.stage)
        frame=asyncio.run(self.exchange(probe))
        self.p.record("drained",frame)
        report.update(frame)

    def run(self,p,wake,emit):
        require(self.p is p and not p.active and not p.real,"window")
        formal=private(p.base/"guard")
        p.control.mkdir(mode=0o700,exist_ok=True)
        private(p.control,True)
        p.path.mkdir(mode=0o700)
        vault.sync_dir(p.base)
        p.record("grant",dict(schema=HANDOVER,authority=asdict(self.grant),instance=p.info["instance"],
                  previous=p.seq,previous_digest=self.admission["continuity_digest"],
                  prefix=self.admission["prefix"],root=self.admission["root"],
                  original_guard=hashed(read(formal)),end=p.until))
        with private(p.closed).open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            ownership(p.base,p.info,self.admission)
            p.active=True
            try:
                frame={}
                wake(None,runpy.run_path(str(BASE/"deploy/chatgpt-probe")),frame,continuity=self)
                require(p.left()>0,"checkpoint_deadline")
                result=commit(p.base,p.info,p.path,self.admission["generation"])
                emit(result)
                return result
            finally:
                p.active=False


def ownership(base,guard,admission):
    # v1 also checks "incomplete", including when run from an older immutable release.
    marker=base/"continuity.owner"
    data=dict(schema=HANDOVER,guard=hashed(guard),root=admission["root"])
    if not os.path.lexists(marker):
        require(not os.path.lexists(base/"incomplete"),"v1_interrupted")
        save(base,"continuity.owner",data)
        save(base,"incomplete",data)
    require(read(marker)==data==read(base/"incomplete"),"mixed_ownership")


def receipts(path):
    """Verify persisted proof against the two durable reservations. No retry path."""
    frame=read(path/"drained")
    details=read(path/"grant")
    g=Grant.load(details["authority"])
    require(frame["root"]==details["root"] and frame["grant"]==g.id
            and path.name=="v2-"+g.id and g.purpose=="synthetic"
            and g.profiles[0].model==native_model.SIMULATED,"checkpoint_grant")
    proof=frame["proof"]
    require(len(proof)==frame["report"]["used"]<=g.calls and
            len(list(path.glob("reservation-*")))==len(list(path.glob("receipt-*")))==len(proof),
            "missing_terminal")
    seen=set()
    for i,h in enumerate(proof,1):
        r=read(path/f"receipt-{i:03}")
        b=read(path/f"reservation-{i:03}")
        require(b["ordinal"]==i and b["policy"]==g.fingerprint and b["grant"]==g.id
                and r["request"] not in seen and hashed(r)==h and
                all(b[k]==r[k] for k in ("request","epoch","grant","provider","model")),
                "receipt_mismatch")
        seen.add(r["request"])
    return details,frame


def commit(base,guard,path,seq):
    """Complete a closed archive. Never infer a terminal from a dead process."""
    info,frame=receipts(path)
    require(info["previous"]==seq and info["original_guard"]==hashed(guard)
            and info["instance"]==guard["instance"] and not os.path.lexists(path/"sealed"),
            "checkpoint_guard")
    ownership(base,guard,info)
    generation=vault.generation(base/"checkpoints")
    stage=path/"stage"
    if generation==seq:
        execute(stage,base,guard,"save")
    result=check(base,guard)
    require(result["generation"]==seq+1 and result["root"]==info["root"] and
            result["continuity_digest"]==frame["digest"] and result["last_grant"]==frame["grant"]
            and result["proofs"]==frame["proof"] and result["epoch"]==frame["epoch"],
            "sealed_replay")
    summary=frame["summary"]
    clean=result["ready"] and not frame["report"]["pending"]
    public=dict(schema=HANDOVER,mode="synthetic",ok=bool(clean and not summary["failures"]),
        root=info["root"],generation=seq+1,epoch=frame["epoch"],provider_turns=0,
        charged=0,simulated=frame["report"]["used"],executions=frame["actions"],
        reason=summary["phase"],replay_matches=True,stopped=True,pending=result["pending"],
        new_checkpoints=1,files=result["files"],bytes=result["bytes"],digest=frame["digest"],
        failures=summary["failures"],automatic_resume=False,external=False)
    save(path,"sealed",public)
    # The stage contains the same private data plus transient IPC artifacts.
    require(shutil.rmtree.avoids_symlink_attacks,"safe_cleanup")
    shutil.rmtree(stage)
    vault.sync_dir(path)
    return public


def latest(base,guard):
    pending=[]
    past={}
    for path in base.glob("v2-*"):
        private(path,True)
        uid(path.name[3:])
        if not os.path.lexists(path/"sealed"):
            pending.append(path)
            continue
        result=read(path/"sealed")
        previous,frame=receipts(path)
        seq=integer(result["generation"],2,vault.MAX_CHECKPOINTS)
        require(previous["original_guard"]==hashed(guard) and frame["digest"]==result["digest"]
                and previous["previous"]==seq-1 and seq not in past,"grant_history")
        past[seq]=result
    return pending,past


def reconcile(base,guard):
    """Only a drained, synthetically verified successor is eligible. Never restart."""
    pending,prior=latest(base,guard)
    if not pending and os.path.lexists(base/"continuity.owner") and prior:
        report=check(base,guard)
        dest=private(base/("v2-"+uid(report["last_grant"])),True)
        if os.path.lexists(dest/"returned"):
            require(report["ready"] and prior.get(report["generation"],{}).get("digest")==
                    report["continuity_digest"],"replay_changed")
            return restore_owner(base,guard,report,dest)
    require(len(pending)==1 and os.path.lexists(base/"continuity.owner"),"no_pending_period")
    path=pending[0]
    require((path/"drained").is_file(),"external_review_required")
    previous=read(path/"grant")
    return commit(base,guard,path,previous["previous"])


def status(base,guard,*,shadow=False):
    event=check(base,guard)
    handover=os.path.lexists(base/"continuity.owner")
    old=os.path.lexists(base/"incomplete") and not handover
    unresolved,prior=latest(base,guard)
    if handover:
        require(read(base/"continuity.owner")==read(base/"incomplete")==dict(schema=HANDOVER,
                  guard=hashed(guard),root=event["root"]),"mixed_ownership")
        matching=prior.get(event["generation"])
        require(unresolved or (matching and event["continuity_digest"]==matching["digest"]),
                "handover_missing")
    event["owner"]="continuity" if handover else "compat"
    event["old_incomplete"]=old
    event["pending_periods"]=len(unresolved)
    event["remaining_snapshots"]=(vault.WAKE_CHECKPOINTS if event["personal"] else
                                   vault.MAX_CHECKPOINTS)-event["generation"]
    event["ready"]=event["ready"] and not old and not unresolved
    event["switch_approved"]=False
    event["live"]=False
    event.pop("proofs")
    if not shadow:
        event.pop("shadow")
    return event


def restore_owner(base,guard,report,dest):
    """Close the two legacy interlocks. Safe if killed after either durable rename."""
    receipt=read(dest/"returned")
    marker=dict(schema=HANDOVER,guard=hashed(guard),root=report["root"])
    require(receipt["guard"]==hashed(guard) and receipt["generation"]==report["generation"]
            and receipt["digest"]==report["continuity_digest"],"return_marker")
    for src in ("incomplete","continuity.owner"):
        if os.path.lexists(dest/src):
            require(not os.path.lexists(base/src) and read(dest/src)==marker,"conflicting_marker")
        else:
            require(read(base/src)==marker,"missing_interlock")
            (base/src).rename(dest/src)
            vault.sync_dir(dest)
            vault.sync_dir(base)
    return dict(ok=True,mode="off",generation=report["generation"],stopped=True,
                replay_matches=True,new_calls=0,new_effects=0,automatic_resume=False)


def entry(action,slot):
    with vault.locked(slot,None,continuity=True) as (base,guard):
        if action=="reconcile":
            require(not os.path.lexists(base.parent/(base.name+".interval")),"personal_disabled")
            return reconcile(base,guard)
        report=status(base,guard,shadow=action=="shadow")
        if action in ("shadow","preflight"):
            return dict(report,ok=report["ready"],mode=action)
        require(report["ready"] and not report["personal"]
                and guard["profile"]==native_model.SIMULATED,"ineligible_transition")
        if action=="return-off":
            require(report["owner"]=="continuity","not_owner")
            last=report["last_grant"]
            dest=private(base/("v2-"+uid(last)),True)
            require(not os.path.lexists(dest/"returned"),"duplicate_return")
            ownership(base,guard,report)
            save(dest,"returned",dict(at=millis(),digest=report["continuity_digest"],
                 generation=report["generation"],guard=hashed(guard)))
            return restore_owner(base,guard,report,dest)
        require(action in ("offline","offline-compat"),"unsupported")
        period=connected.Connected(slot,base,guard,real=False,
               continuity=Window(report,compat=action=="offline-compat"))
        trial=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        return period.run_joined(trial["launch"],emit=lambda _:None)
