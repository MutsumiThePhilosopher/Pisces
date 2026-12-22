"""One foreground grant. v1 guard -> v2 sealed HOME -> immutable successor.

Path choices are fixed by the operator. A private advance requires the exact
stopped prefix and a new, non-renewing foreground authorization.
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
from pisces_h01.continuity.policy import Backend, Grant, MIXED, UNLIMITED
from pisces_h01.continuity.providers.codex_session import Codex
from . import (archive_policy, connected, managed_slots, night_review, period_grant,
               period_service, sealed, slack_pair, vault, web_gate)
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


def sealed_args(folder, origin, guard, mode, *, pipe=None, channels=(),source=None):
    home=home_of(guard)
    require(folder==folder.resolve(strict=True) and folder.is_dir() and
            folder.stat().st_uid==(os.geteuid() or 65534) and not folder.stat().st_mode&0o077,
            "stage_boundary")
    worker=mode=="compute"
    require(worker==(pipe is not None)==bool(channels),"worker_isolation")
    require((mode=="recover")==bool(source),"recovery_mount")
    if source:
        require(source.resolve(strict=True)==source and source.parent.parent==origin
                and source.name=="stage" and source.is_dir() and source.stat().st_uid==folder.stat().st_uid
                and not source.stat().st_mode&0o077,"recovery_mount")
    checkpoint=None if worker else (source or origin/"checkpoints")
    role="wake-resume" if os.path.lexists(origin.parent/(origin.name+".interval")) else "local-resume"
    initial=sealed.controller(home,role,channels if worker else None,
                              checkpoints=checkpoint,save=mode=="save")
    i=initial.index(str(home))
    require(initial[i-1]=="--bind" and initial[i+1]==str(home),"fixed_mount")
    initial[i]=str(folder)
    suffix=[PROGRAM,"--controller",one(mode,("audit","restore","compute","save","recover","diagnose"))]
    if worker:
        suffix.extend(str(v) for v in (pipe,*channels))
    return [*initial[:initial.index(str(sealed.PROGRAM))],*suffix]


def provision(path):
    path.mkdir(mode=0o700)
    if not os.geteuid():
        os.chown(path,65534,65534)


def execute(folder,base,guard,mode,**data):
    if period_service.parent(base,guard):
        require(folder.parent.parent==base and mode in ("restore","save"),"isolated_stage")
        expected="stage"
        if mode=="save" and "recovery" in receipts(folder.parent)[1]:
            expected="recovered"
        # The private unit derives the same fixed mount from the verified frame.
        require(folder.name==expected,"isolated_stage")
        return period_service.snapshot(mode,base,uid(folder.parent.name[3:]))
    cap=archive_policy.limit(base,guard)
    data.update(capacity=cap,personal=archive_policy.personal(base),wide=archive_policy.image(base,guard))
    source=data.pop("source",None)
    p=subprocess.run(sealed_args(folder,base,guard,mode,source=source),env=environment(guard),
             input=canonical(dict(data,guard=guard)).encode(),stdout=subprocess.PIPE,timeout=120)
    require(not p.returncode,"sealed_"+mode)
    return parse(p.stdout,65536) if p.stdout else {}


def check(base,guard):
    if period_service.parent(base,guard):
        return period_service.snapshot("check",base)
    personal=os.path.lexists(base.parent/(base.name+".interval"))
    seq=vault.generation(base/"checkpoints",archive_policy.limit(base,guard))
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
    """Cognition on the original root, owned by one operator for exactly this foreground period."""
    def __init__(self, admission, *, compat=False, paired=False, authority=None, scale=False, dual=False, priced=False, span=None, extended=False, long_stream=False, owl=False):
        require(span is None or (dual and authority is not None and not scale),"span_binding")
        require(not extended or priced,"synthetic_span")
        self.span=span
        self.confirmed={}
        self.previous={}
        self.pairing=None
        require(not long_stream or extended,"synthetic_long")
        require(not owl or long_stream and authority is None and span is None,"synthetic_owl")
        self.owl=owl
        self.long_stream=long_stream
        self.extended=extended
        require(not priced or (dual and scale and authority is None),"synthetic_amount")
        self.priced=priced
        require(not scale or paired and compat and authority is None,"capacity_synthetic")
        require(not dual or (paired and compat),"dual_scope")
        self.dual=dual
        self.scale=scale
        self.authority=authority
        self.compat=compat
        self.paired=paired
        self.admission=admission
        self.p=self.grant=None

    def configure(self,p):
        from . import period_resume,period_span
        require(p.real is (self.authority is not None) and
                p.info["profile"]==(period_grant.LIVE if p.real else native_model.SIMULATED) and
                (not p.real or self.paired and self.compat and period_service.parent(p.base,p.info)) and
                os.path.lexists(p.control)==self.paired and self.admission["generation"]==p.seq and
                p.seq<archive_policy.limit(p.base,p.info)
                and (self.admission["ready"] or p.real and type(self.span) is period_span.Span
                     and period_resume.eligible(self.admission,self.span.obj))
                and self.admission["personal"]==self.paired
                and (not self.paired or self.compat) and self.p is None,"ineligible_transition")
        archive_policy.room(p.base,wide=archive_policy.image(p.base,p.info))
        if self.paired:
            require(not p.cause(),"paired_scope")
            self.admission["after"]=validate_personal(p,self.admission)
        self.p=p
        if p.real:
            from . import period_pair
            policy=period_pair if self.dual else period_grant
            if self.span is None:
                self.grant=policy.authorize(p,self.admission,self.authority)
            else:
                from .period_span import Span
                require(type(self.span) is Span and self.dual,"span_binding")
                self.grant=self.span.authorize(p,self.admission)
                if self.grant.rest_ms==0:
                    # The initial wait at each accounting boundary must use
                    # the same signed setting as subsequent foreground rounds.
                    from .compat_history import last_seal
                    self.admission["after"]=last_seal(p.base)
            self.path(self.grant.id)
        else:
            self.simulation()
        require(p.left()>limits.COMMIT_SECONDS+30 and not any(os.path.lexists(p.control/k)
                for k in ("stop","pause","drain")),"operator_stop")

    def path(self,period):
        p=self.p
        p.path=p.base/("v2-"+period)
        p.closed=p.path/"grant"
        if not self.paired:
            p.control=p.base/"continuity-control"
        self.stage=p.path/"stage"

    def simulation(self,*,rounds=1,terra_verified=None,terra_target_tokens=None,autonomous_output=15000):
        require(autonomous_output==15000 or self.owl and autonomous_output==limits.PAIRED_OUTPUT,
                "synthetic_output")
        p=self.p
        ctrl=p.controls
        require(not p.real and 1<=integer(rounds)<=min(p.limit,ctrl.shared_rounds),"synthetic_rounds")
        p.requests=min(p.requests,(180 if self.scale else 12) if self.paired else native_model.CALLS)
        p.limit=rounds
        duration=min(rounds*native_model.SECONDS+(rounds-1)*p.rest,ctrl.shared_seconds)
        p.until=min(p.started+duration,p.until)
        p.deadline=min(p.deadline,p.elapsed()+duration)
        period=uuid4()
        self.path(period)
        b=Backend("codex",native_model.SIMULATED,"codex_ephemeral",p.requests,("synthetic",),
                  roles=("monolith","recap","responder","notes") if self.paired else ("monolith","recap"),
                  max_output=max(ctrl.max_output,ctrl.shared_max_output))
        self.grant=Grant(period,(p.until-limits.COMMIT_SECONDS)*1000,
                 (duration-limits.COMMIT_SECONDS)*1000,p.requests,"codex",(b,),mode="active",
                 policy_version="compat.2" if self.compat else "v1",paired_dm=self.paired,
                 reply_parts=3 if self.paired else 1,followups=self.paired,
                 initiative_limit=1 if self.paired else 0,
                 receive=ctrl.shared_max_output,ordinary_receive=ctrl.max_output,
                 effort=ctrl.autonomous_effort,ordinary_effort=ctrl.ordinary_effort,
                 inactivity_ms=ctrl.shared_timeout*1000,rounds=p.limit,rest_ms=p.rest*1000)
        if self.dual:
            from .period_pair import paired
            self.grant=paired(self.grant,live=False)
            if self.priced:
                from dataclasses import replace
                from pisces_h01.continuity.providers.tariff import companion
                from pisces_h01.continuity.policy import window
                from pisces_h01.meter import TARGET
                flash=companion(p.requests,"synthetic",money=True,extended=self.extended,
                                output=autonomous_output if self.long_stream else 4096,target=TARGET if self.long_stream else None)
                if self.extended:
                    # Exercise a later accounting block with a separately scoped DM floor.
                    p.carry=dict(span=uuid4(),block=1,monetary=True,terra_spent=12000,prior_peak=500,
                                 origin=p.started-14400,inbox_start=p.started,until=p.until)
                    from .period_span import verified_terra
                    terra=replace(b,max_output=autonomous_output)
                    self.grant=replace(self.grant,profiles=(verified_terra(
                                  window(terra,terra_target_tokens or TARGET) if self.long_stream else terra,terra_verified),flash),
                                  flash_paid_micro=500,terra_spent=12000,receive=autonomous_output,
                                  scheduling=replace(self.grant.scheduling.window(),image_cognition=self.owl)
                                  if self.long_stream else self.grant.scheduling)
                else:
                    self.grant=replace(self.grant,profiles=(b,flash),flash_paid_micro=0)

    async def exchange(self,probe,auth):
        p=self.p
        g=self.grant
        env=environment(p.info)
        require(p.active and not p.cause() and g.calls==p.requests,"no_authority")
        init=execute(self.stage,p.base,p.info,"restore",generation=p.seq,personal=self.paired,
              state=self.admission["continuity_digest"],root=self.admission["root"],
              prefix=self.admission["prefix"])
        require(init["epoch"]==self.admission["epoch"],"epoch_mismatch")
        outer=period_service.parent(p.base,p.info)
        from . import originals
        sources=originals.for_grant(p.base,p.info,g,getattr(p,"carry",{}))
        require("source_catalogue" not in self.admission, "source_override")
        if sources is not None:
            self.admission["source_catalogue"]=sources.index
        with ExitStack() as stack:
            from pisces_h01.continuity.policy import PublicGrant
            checker=None
            if type(g) is PublicGrant:
                from .public_filter import Filter
                # Finish private indexing before starting the controller's 15s launch clock.
                checker=await asyncio.to_thread(stack.enter_context,Filter(sources))
            server,client=socket.socketpair()
            stack.enter_context(server)
            with client:
                if outer:
                    write_private(p.path/"admission",b"")
                    vault.sync_dir(p.path)
                    cmd=period_service.command("compute",p.base,g.id,max(130,int(p.left())))
                    proc=subprocess.Popen(cmd,env=sealed.BASE_ENV,stdin=client,stdout=client)
                else:
                    mounts=sealed.untrusted_mounts(self.stage,init["root"],personal=self.paired)
                    pool=managed_slots.Pool(stack,mounts,g.calls,logical_home=home_of(p.info),
                                            sources=sources,tool_seconds=g.tool_seconds)
                    fd=client.fileno()
                    cmd=sealed_args(self.stage,p.base,p.info,"compute",pipe=fd,channels=pool.fds)
                    proc=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                                          pass_fds=(fd,*pool.fds))
            stack.callback(sealed.stop,proc)
            port=await Port.connect(server)
            from pisces_h01.continuity.providers.compat import Ephemeral
            provider=Ephemeral(g,probe,auth) if self.compat else Codex(g.profiles[0],ModelStub(probe))
            store=slack_pair.Store() if p.real else offline_store(p,stack) if self.paired else None
            boss=Authority(p,port,g,provider,self.admission,store=store)
            if self.previous:
                boss.mail.previous=self.previous
            if checker is not None:
                boss.attach_web(web_gate.PairedReads(boss,checker))
            elif g.web_reads:
                boss.attach_web(web_gate.Reads(p.slot,p.elapsed(),live=True,
                            duration=p.until-p.started))
            following=asyncio.create_task(asyncio.to_thread(proc.wait,timeout=max(1,p.left()-30))
                       if outer else asyncio.to_thread(pool.run,proc,p.deadline-30))
            stream=None
            try:
                await port.send("launch",admission=self.admission,guard=p.info,grant=asdict(g),started=p.started)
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
                if self.span:
                    self.confirmed=dict(boss.mail.confirmed)
                return report
            finally:
                if stream and not stream.done():
                    stream.cancel()
                if proc.poll() is None:
                    sealed.stop(proc)
                await asyncio.gather(following,*([stream] if stream else []),return_exceptions=True)
                await port.close()

    def launch(self,auth,probe,report):
        require((auth is not None) is self.p.real and self.p.active and
                (not self.p.real or auth["pin"]==self.p.info["profile"]==period_grant.LIVE)
                and not os.path.lexists(self.stage),"operator_authority")
        provision(self.stage)
        frame=asyncio.run(self.exchange(probe,auth))
        self.p.record("drained",frame)
        report.update(frame)

    def run(self,p,wake,emit):
        require(self.p is p and not p.active and self.grant.purpose==
                ("private" if p.real else "synthetic"),"window")
        probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
        if p.real:
            trial=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
            auth=trial["authorized"](probe)
            require(auth["pin"]==p.info["profile"],"model_pin")
            with slack_pair.Store().locked() as store:
                binding=store.verify()["binding"]
                self.pairing=hashed(binding)
                if self.dual:
                    from .period_echo import verified_pair
                    pair=verified_pair(store,p.info["instance"],binding)
                    if self.span and self.span.obj.get("pair"):
                        require(pair==self.span.obj["pair"],"pairing_changed")
                    if pair:
                        self.admission["pair_digest"]=pair
            if self.span and self.span.previous_feedback:
                carry,self.previous=self.span.previous_feedback.match(
                    self.grant,p.carry,self.admission,self.pairing)
                self.admission["previous_feedback"]=carry
        else:
            auth=None
        formal=private(p.base/"guard")
        p.control.mkdir(mode=0o700,exist_ok=True)
        private(p.control,True)
        p.path.mkdir(mode=0o700)
        vault.sync_dir(p.base)
        p.record("grant",dict(schema=HANDOVER,authority=asdict(self.grant),instance=p.info["instance"],
                  previous=p.seq,previous_digest=self.admission["continuity_digest"],
                  prefix=self.admission["prefix"],root=self.admission["root"],
                  original_guard=hashed(read(formal)),start=p.started,end=p.until,
                  **({"carry":p.carry} if self.dual and p.real else {})))
        with private(p.closed).open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            ownership(p.base,p.info,self.admission)
            p.active=True
            try:
                frame={}
                wake(auth,probe,frame,continuity=self)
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
    from .period_pair import ORIGINAL
    frame=read(path/"drained")
    details=read(path/"grant")
    g=Grant.load(details["authority"])
    carry=details.get("carry",{})
    if g.purpose=="private" and (g.scheduling.unified_agency or g.event_dm or "agency" in carry
                                 or g.initiative_limit==UNLIMITED or carry.get("material")==ORIGINAL):
        from .period_epoch import check_agency
        folder=private(path.parent/("span-"+uid(carry.get("span"))),True)
        record=read(folder/"authority")
        require(record["stamp"]==carry.get("authority")==hashed(record["terms"]),"agency_authority")
        check_agency(record["terms"],carry,g)
    require(frame["root"]==details["root"] and frame["grant"]==g.id
            and path.name=="v2-"+g.id and (g.purpose=="synthetic" and
                g.profiles[0].model==native_model.SIMULATED or
                g.purpose=="private" and g.paired_dm and g.policy_version in ("compat.2",MIXED)
                and g.profiles[0].model==period_grant.LIVE),"checkpoint_grant")
    proof=frame["proof"]
    unused=frame.get("recovery",{}).get("outer")
    require(frame.get("channels",g.calls)==g.calls and len(proof)==frame["report"]["used"]<=g.calls and
            len(list(path.glob("reservation-*")))==len(proof)+int(bool(unused))<=g.calls and
            len(list(path.glob("receipt-*")))==len(proof),"missing_terminal")
    if unused:
        n=len(proof)+1
        held=read(path/f"reservation-{n:03}")
        require(g.policy_version==MIXED and frame["recovery"]["schema"]=="pisces.unsubmitted/1"
                and frame["recovery"]["refused"]==unused["request"]==held["request"]
                and held["grant"]==g.id and held["policy"]==g.fingerprint
                and held["ordinal"]==n==unused["ordinal"] and held["provider"]=="deepseek"
                and held["hash"]==unused["packet"] and hashed(held)==unused["stamp"]
                and not os.path.lexists(path/f"receipt-{n:03}"),"invalid_unused_reservation")
    seen=set()
    for i,h in enumerate(proof,1):
        r=read(path/f"receipt-{i:03}")
        b=read(path/f"reservation-{i:03}")
        require(not g.scheduling.unified_agency or b.get("role")!="responder","unified_author")
        require(not g.event_dm or b.get("role") not in ("responder","notes"),"event_dm_scope")
        require(b["ordinal"]==i and b["policy"]==g.fingerprint and b["grant"]==g.id
                and r["request"] not in seen and hashed(r)==h and
                all(b[k]==r[k] for k in ("request","epoch","grant","provider","model")),
                "receipt_mismatch")
        seen.add(r["request"])
    if g.paired_dm:
        require("mail" in frame and frame["mail"]["attempts"]<=g.calls*g.reply_parts,
                "mail_evidence")
        status={}
        attempts=list(path.glob("mail-attempt-*"))
        require(len(attempts)==len(list(path.glob("mail-receipt-*")))==frame["mail"]["attempts"],
                "mail_unsettled")
        for attempt in attempts:
            record=read(attempt)
            key=uid(record["key"])
            result=read(path/("mail-receipt-"+key))
            require(attempt.name=="mail-attempt-"+key and result["key"]==key and
                    record["request"] in seen and record["grant"]==result["grant"]==g.id and
                    result["status"] in ("delivered","simulated","skipped","failed","unconfirmed")
                    and (result["status"]!="delivered" or g.purpose=="private")
                    and (result["status"]!="simulated" or g.purpose=="synthetic")
                    and record["purpose"] in ("reply","answer","share")
                    and (not g.event_dm or record["purpose"]=="share")
                    and 1<=record["index"]<=g.reply_parts,"mail_receipt")
            status[key]=result["status"]
        confirmed={k:("sent" if v=="delivered" else v) for k,v in status.items()
                   if v in ("delivered","simulated")}
        require(hashed(status)==frame["mail"]["proof"] and hashed(confirmed)==frame["confirmed_hash"]
                and ("unconfirmed" in status.values())==frame["mail"]["unknown"]
                and len(confirmed)==frame["mail"]["simulated"]+frame["mail"]["sent"],
                "mail_reconciliation")
    return details,frame


def commit(base,guard,path,seq):
    """Complete a closed archive. Never infer a terminal from a dead process."""
    info,frame=receipts(path)
    require(info["previous"]==seq and info["original_guard"]==hashed(guard)
            and info["instance"]==guard["instance"] and not os.path.lexists(path/"sealed"),
            "checkpoint_guard")
    ownership(base,guard,info)
    generation=vault.generation(base/"checkpoints",archive_policy.limit(base,guard))
    from . import period_late
    recovered="recovery" in frame
    stage=path/("recovered" if recovered else "stage")
    extra=[]
    if recovered:
        extra=frame["refused_proof"]
        if type(extra) is str:
            extra=[extra]
        require(type(extra) is list and len(extra)==frame["recovery"]["local_slots"] and
                len(extra)==frame["report"]["refused_local"] and
                (len(extra)==0 if period_late.is_closed_frame(frame) else 1<=len(extra)<=2),
                "reconcile_count")
    if generation==seq:
        execute(stage,base,guard,"save",generation=seq)
    result=check(base,guard)
    require(result["generation"]==seq+1 and result["root"]==info["root"] and
            result["continuity_digest"]==frame["digest"] and result["last_grant"]==frame["grant"]
            and result["proofs"]==frame["proof"]+extra
            and result["epoch"]==frame["epoch"],
            "sealed_replay")
    summary=frame["summary"]
    clean=result["ready"] and not frame["report"]["pending"]
    public=dict(schema=HANDOVER,mode="synthetic",ok=bool(clean and not summary["failures"]),
        root=info["root"],generation=seq+1,epoch=frame["epoch"],provider_turns=0,
        charged=0,simulated=frame["report"]["used"],executions=frame["actions"],
        reason=summary["phase"],replay_matches=True,stopped=True,pending=result["pending"],
        new_checkpoints=1,channels=frame.get("channels"),files=result["files"],bytes=result["bytes"],digest=frame["digest"],
        failures=summary["failures"],automatic_resume=False,external=False)
    if info["authority"]["purpose"]=="private":
        public.update(mode="private",provider_turns=None,simulated=0,charged=None,
            external=True,reserved=frame["report"]["used"],usage=frame["report"]["providers"])
    if "mail" in frame:
        require(result["confirmed_hash"]==frame["confirmed_hash"] and
                result["conversation_version"]==frame["mail"]["version"], "archived_mail")
        from . import compat_history
        public["compatibility"]=dict(schema=compat_history.FORMAT,grant=frame["grant"],
                                      prefix=result["prefix"],usage=result["usage_anchor"])
        public["mail"]=frame["mail"]
        public["ok"]=public["ok"] and not any(frame["mail"][k] for k in ("fault","unknown"))
    if recovered:
        public.update(recovered=True,interrupted=True,prior_phase=frame["recovery"]["prior_phase"],
                      unsubmitted=len(extra),new_calls=0,new_effects=0,
                      invalid_tool=bool(frame["recovery"].get("invalid_tool")),
                      output_limit=bool(frame["recovery"].get("limit")))
    save(path,"sealed",public)
    if period_late.is_closed_frame(frame):
        period_late.close_span(path,info,frame,public)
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
        seq=integer(result["generation"],2,archive_policy.limit(base,guard))
        require(previous["original_guard"]==hashed(guard) and frame["digest"]==result["digest"]
                and previous["previous"]==seq-1 and seq not in past,"grant_history")
        if "mail" in frame:
            require(frame["mail"]==result["mail"],"archived_mail")
        past[seq]=result
    return pending,past


def reconcile(base,guard):
    """Only a drained, verified successor is eligible. Never restart."""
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
    event["capacity"]=archive_policy.limit(base,guard)
    event["wide_archive"]=archive_policy.image(base,guard)
    event["remaining_snapshots"]=event["capacity"]-event["generation"]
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


def entry(action,slot,raw=None):
    with vault.locked(slot,None,continuity=True) as (base,guard):
        if action in ("extend-archive","extend-image"):
            require(archive_policy.personal(base) and
                    ((not os.geteuid() and guard["profile"]=="gpt-6.1-terra") or
                     (os.geteuid() and guard["profile"]==native_model.SIMULATED)),
                    "storage_scope")
            if action=="extend-image":
                return archive_policy.approve_image(base,guard,status(base,guard))
            return archive_policy.approve(base,guard)
        if action in ("verify-closed","seal-closed"):
            from . import period_recovery
            return period_recovery.start(base,guard,action)
        if action=="reconcile":
            require(os.geteuid()==0 or guard["profile"]==native_model.SIMULATED,"operator_only")
            return reconcile(base,guard)
        report=status(base,guard,shadow=action=="shadow")
        if action in ("shadow","preflight"):
            return dict(report,ok=report["ready"],mode=action)
        if action in ("check-restart","allow-restart"):
            from . import period_restart
            return period_restart.run(slot,base,guard,report,
                                      check=action=="check-restart",binding=raw)
        if action in ("check-until","allow-until"):
            from . import period_span
            return period_span.run(slot,base,guard,report,raw,action=="check-until")
        if action in ("check-terra","allow-terra","check-dual","allow-dual"):
            from . import period_pair
            require(raw and not os.geteuid(),"operator_only")
            dual=action.endswith("-dual")
            period=connected.Connected(slot,base,guard,real=True,
                    continuity=Window(report,compat=True,paired=True,authority=raw,dual=dual))
            if action.startswith("check-"):
                policy=period_pair if dual else period_grant
                return policy.describe(period.continuity.grant)
            trial=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
            return period.run_joined(trial["launch"],emit=lambda _:None)
        if action in ("return-off","check-return"):
            require(report["ready"] and (guard["profile"]==native_model.SIMULATED or
                    not os.geteuid() and report["personal"] and guard["profile"]==period_grant.LIVE),
                    "ineligible_transition")
            require(report["owner"]=="continuity","not_owner")
            last=report["last_grant"]
            dest=private(base/("v2-"+uid(last)),True)
            require(not os.path.lexists(dest/"returned"),"duplicate_return")
            if report["personal"]:
                audit=night_review.review(slot,True,returning=report)
                require(audit["closed"] and audit["verified"] and
                        not audit["reconciled"]["slack_unconfirmed"],"compat_history")
            if action=="check-return":
                return dict(ok=True,mode="check-return",ready=True,generation=report["generation"],
                            stopped=True,new_calls=0,new_effects=0,automatic_resume=False)
            ownership(base,guard,report)
            save(dest,"returned",dict(at=millis(),digest=report["continuity_digest"],
                 generation=report["generation"],guard=hashed(guard)))
            return restore_owner(base,guard,report,dest)
        require(report["ready"] and report["personal"]==(action in ("offline-paired","offline-scale","offline-dual","offline-amount","offline-budget","offline-long","offline-owl"))
                and guard["profile"]==native_model.SIMULATED,"ineligible_transition")
        require(action in ("offline","offline-compat","offline-paired","offline-scale","offline-dual","offline-amount","offline-budget","offline-long","offline-owl"),"unsupported")
        period=connected.Connected(slot,base,guard,real=False,
               continuity=Window(report,compat=action!="offline",paired=report["personal"],
                                 scale=action in ("offline-scale","offline-amount","offline-budget","offline-long","offline-owl"),
                                 dual=action in ("offline-dual","offline-amount","offline-budget","offline-long","offline-owl"),
                                 priced=action in ("offline-amount","offline-budget","offline-long","offline-owl"),
                                 extended=action in ("offline-budget","offline-long","offline-owl"),
                                 long_stream=action in ("offline-long","offline-owl"),owl=action=="offline-owl"))
        trial=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        return period.run_joined(trial["launch"],emit=lambda _:None)


def validate_personal(p, report):
    """Check the old closed ledger at the transition. Never repair or reuse an old grant."""
    require(not any(os.path.lexists(p.control/k) for k in ("stop","pause","drain"))
            and night_review.closed_marker(p.control).is_file(),"operator_stop")
    if report["owner"]=="compat":
        metrics=night_review.authorize_dialog(p.slot,p.real,p.seq)
        require(not metrics["slack_unconfirmed"],"unconfirmed_post")
        for folder in p.base.glob("period-*"):
            require((private(folder,True)/"closed").is_file(),"inspect_prior_period")
        old=connected.focus.status(p.slot)
        if old.get("start"):
            require(old["closed"] and not old["active"] and not old["pending"] and not old["issue"]
                    and old["real"] is p.real and old["closed"]["ended"]<=p.clock(),"old_owner")
        if p.real:
            from .compat_history import last_seal
            return max(old["closed"]["ended"] if old.get("start") else 0,
                       last_seal(p.base))+p.rest
    else:
        pending,history=latest(p.base,p.info)
        from .period_span import Span
        span=getattr(getattr(p,"continuity",None),"span",None)
        require(not pending and history and max(history)==p.seq and
                (history[p.seq]["ok"] or p.real and type(span) is Span and
                 span.reviewed_parent(report,history[p.seq]))
                and not history[p.seq]["mail"]["unknown"],"incomplete_handoff")
        if p.real:
            from .compat_history import last_seal
            return last_seal(p.base)+p.rest
    return 0


def offline_store(p, stack):
    """In-process simulated Slack Web API. This mode cannot access a paired account."""
    import secrets
    from . import slack_api as api
    require(not p.real and p.info["profile"]==native_model.SIMULATED,"synthetic_only")
    directory=Path(stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp")))
    owner={"workspace":"https://synthetic-pool.slack.com/","user":"U01TESTABC"}
    bot=dict(ok=True,team_id="T0100DEMO",bot_id="B0100DEMO",
             user_id="U0100DEMO",url=owner["workspace"])
    room=dict(user=owner["user"],id="D01TESTABC",is_im=True)
    binding=dict(team=bot["team_id"],bot=bot["bot_id"],actor=bot["user_id"],
                 peer=room["user"],channel=room["id"])
    item=dict(user=owner["user"],type="message",text="Compare the endings.",
              ts=f"{p.started}.999123")
    def simulate(token,method,data):
        api.token_syntax(token)
        scopes=set(api.SCOPES)
        if method=="auth.test":
            return bot,scopes
        if method=="conversations.open":
            require(data=={"users":owner["user"],"return_im":True},"scope")
            return dict(ok=True,channel=room),scopes
        require(data["channel"]==room["id"],"scope")
        if method=="conversations.history":
            return dict(ok=True,messages=[item],has_more=False),scopes
        require(method=="chat.postMessage","scope")
        return dict(ok=True,channel=room["id"],ts=item["ts"]),scopes
    store=slack_pair.Store(directory/"operator",rpc=simulate)
    with store.locked(creating=True):
        write_private(store.owner,canonical(owner).encode())
        write_private(store.creds,canonical(dict(token="xox"+"b-"+secrets.token_hex(19),
                         binding=binding,after=f"{p.started-1}.000100")).encode())
    return store
