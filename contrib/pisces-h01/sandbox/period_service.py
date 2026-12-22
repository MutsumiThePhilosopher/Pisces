"""Systemd boundary for a single foreground owner. No installed daemon.

The operator retains only the other end of an anonymous channel. The supervisor
never receives a command, mount path, credential or program over it. All mounts
and sandbox descriptors are fixed before the controller exists.
"""
from __future__ import annotations

from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import runpy
import socket
import subprocess
import time

from pisces_h01.codec import canonical, hashed, one, parse, require, uid
from pisces_h01.config import private
from pisces_h01.continuity.policy import Grant, MIXED
from . import managed_slots, sealed, vault
from .native import BASE


def runtime():
    return not os.geteuid() and os.getenv("INVOCATION_ID") and os.path.ismount("/tmp") and (
           Path("/proc/thread-self/children").is_file() and
           {name for i,name in socket.if_nameindex()}<={"lo"})


def parent(base, guard):
    """All root private launches keep both the old bwrap and private unit boundaries."""
    return not os.geteuid() and not runtime()


def command(mode,base,period=None,seconds=360):
    require(not os.geteuid() and base.parent==vault.ROOT and vault.NAME.fullmatch(base.name),
            "operator_slot")
    one(mode,("check","restore","compute","save","verify-closed","seal-closed"))
    lab=runpy.run_path(str(BASE/"deploy/sealed-lab"))
    args=lab["unit"](max(130,min(seconds,10800)))[:-2]
    args.extend(["-p","LimitNOFILE=4096"])
    suffix=[str(BASE/"deploy/pisces-continuity"),"--supervise",mode,base.name]
    if mode!="check":
        path=private(base/("v2-"+uid(period)),True)
        stage=path/"stage"
        require(stage.is_dir() and stage.resolve(strict=True)==stage,"stage")
        if mode=="save":
            args.extend(["-p","ReadWritePaths="+str(base/"checkpoints")])
        elif mode=="seal-closed":
            dest=path/"recovered"
            require(dest.is_dir() and dest.resolve(strict=True)==dest,"recovery_target")
            args.extend(["-p","ReadWritePaths="+str(dest)])
        elif mode!="verify-closed":
            args.extend(["-p","ReadWritePaths="+str(stage)])
            if mode=="compute":
                args.extend(["-p","ReadWritePaths="+str(private(path/"admission"))])
        suffix.append(period)
    return [*args,"--",*suffix]


def snapshot(mode,base,period=None):
    p=subprocess.run(command(one(mode,("check","restore","save","verify-closed","seal-closed")),base,period),
            stdout=subprocess.PIPE,stdin=subprocess.DEVNULL,env=sealed.BASE_ENV,timeout=240)
    require(p.returncode==0,"snapshot_"+mode)
    return parse(p.stdout,65536)


def held(path):
    # Never proceed on the mere existence of a previous owner's file.
    with private(path).open("rb") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def supervise(args):
    from . import managed_period as window
    require(runtime() and len(args) in (2,3),"sealed_unit")
    mode,slot,*etc=args
    base,guard=vault.layout(slot)
    if mode=="check":
        require(not etc,"check_slot")
        print(canonical(window.check(base,guard)),flush=True)
        return 0
    require(len(etc)==1 and held(base/"guard"),"sole_owner")
    grant_id=uid(etc[0])
    path=private(base/("v2-"+grant_id),True)
    details=window.read(path/"grant")
    grant=Grant.load(details["authority"])
    stage=path/"stage"
    seq=details["previous"]
    require(grant.id==grant_id and details["schema"]==window.HANDOVER
            and details["instance"]==guard["instance"] and hashed(guard)==details["original_guard"]
            and grant.paired_dm and guard["profile"]==grant.profiles[0].model
            and grant.policy_version in ("compat.2",MIXED) and grant.mode=="active"
            and not (path/"sealed").exists(),"period_guard")
    if mode in ("verify-closed","seal-closed"):
        from . import period_recovery
        result=period_recovery.inspect(base,guard,path,mode)
    elif mode=="save":
        _,frame=window.receipts(path)
        if "recovery" in frame:
            stage=path/"recovered"
        result=window.execute(stage,base,guard,"save",generation=seq)
    else:
        require(held(path/"grant") and not (path/"drained").exists() and
                time.time()<grant.until_ms/1000,"expired")
        if mode=="restore":
            result=window.execute(stage,base,guard,"restore",generation=seq,
                                state=details["previous_digest"],root=details["root"],
                                prefix=details["prefix"])
        else:
            require(mode=="compute","phase")
            with private(path/"admission").open("r+b") as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                require(not f.read(1),"repeated_controller")
                f.write(b"spent")
                f.flush()
                os.fsync(f.fileno())
            # The stage is owned by the unprivileged controller. Never use a
            # caller-selected mount from it. Pin the fixed synthetic/private paths.
            with socket.socket(fileno=os.dup(0)) as conn:
                require(conn.family==socket.AF_UNIX and conn.type==socket.SOCK_STREAM and
                        os.fstat(0).st_ino==os.fstat(1).st_ino,"control_fd")
                return compute(base,guard,stage,grant,details,conn)
    print(canonical(result),flush=True)
    return 0


def compute(base,guard,stage,grant,details,conn):
    from . import managed_period as window
    mounts=sealed.untrusted_mounts(stage,details["root"],personal=True)
    with ExitStack() as stack:
        from . import originals
        sources=originals.for_grant(base,guard,grant,details.get("carry",{}))
        pool=managed_slots.Pool(stack,mounts,grant.calls,logical_home=window.home_of(guard),
                                sources=sources,tool_seconds=grant.tool_seconds)
        channel=conn.fileno()
        cmd=window.sealed_args(stage,base,guard,"compute",pipe=channel,channels=pool.fds)
        proc=subprocess.Popen(cmd,env=window.environment(guard),stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL,pass_fds=(channel,*pool.fds))
        stack.callback(sealed.stop,proc)
        until=time.monotonic()+max(0,details["end"]-time.time()-30)
        return pool.run(proc,until)
