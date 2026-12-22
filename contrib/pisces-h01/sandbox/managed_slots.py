"""Sealed v2 jobs on kernels without nested unprivileged user namespaces.

All bind sources and every channel are fixed before starting the controller.
The privileged parent only watches readability and child exit. It never reads
a path, command, status, descriptor or message from an unprivileged channel.
Each stage is private and single-use, including after failure.
"""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
from pathlib import Path
import re
import selectors
import socket
import stat
import subprocess
import tempfile
import time

from pisces_h01.codec import number, public_data, require, uid
from pisces_h01.continuity.actions import Result, collect, confirm_timeout
from pisces_h01.channel import DEFAULT_TOOL_SECONDS, MAX_TOOL_SECONDS, TOOL_SECONDS, receive_async
from pisces_h01.continuity.stage import FOLDERS
from . import execute, sealed, slots
from .native import BASE

EXIT=b"job_namespace_closed"


def root(home,index):
    return Path(home)/"tmp"/("stage-%03d"%index)


class Pool:
    """Trusted outside of both sandboxes. 180 slots share pinned read-only mount sources."""
    def __init__(self, stack, c, count, *, auxiliary=False, logical_home=None, sources=None,
                 tool_seconds=DEFAULT_TOOL_SECONDS):
        # Only the trusted launcher supplies this. Keep the existing nine seconds
        # for namespace startup and drainage outside the worker's execution clock.
        self.drain_seconds=number(tool_seconds,1,MAX_TOOL_SECONDS,integer=True)+9
        require(1<=count<=180 and c.identity.name in ("testfish","pisces"),"worker_count")
        self.queue=stack.enter_context(selectors.DefaultSelector())
        self.args={}
        self.inputs=[]
        self.fds=[]
        self.live={}
        self.env=execute.block_env(c,"","/tmp/run",-1,True)
        self.env[TOOL_SECONDS]=str(tool_seconds)
        home=c.identity.parents[1]
        owner=home.stat()
        table={}
        def pin(args):
            result=list(args)
            files=[]
            for i,opt in enumerate(args):
                if opt not in ("--ro-bind","--bind"):
                    continue
                path=Path(args[i+1])
                # bwrap consumes a bind fd. One source at two destinations needs two handles.
                key=(opt,path,args[i+2])
                if key not in table:
                    require(path.is_absolute() and path.resolve(strict=True)==path,"pin_path")
                    fd=os.open(path,os.O_PATH|os.O_NOFOLLOW|os.O_CLOEXEC)
                    stack.callback(os.close,fd)
                    mode=os.fstat(fd).st_mode
                    require(stat.S_ISDIR(mode) or
                            (opt=="--ro-bind" and stat.S_ISREG(mode)),"pin_type")
                    table[key]=fd
                fd=table[key]
                files.append(fd)
                result[i:i+2]=[opt+"-fd",str(fd)]
            require(files and not any(k in result for k in ("--bind","--ro-bind")),"mount_pin")
            return result,tuple(set(files))
        with tempfile.TemporaryFile(dir="/tmp") as f:
            execute.filter_fd(f)
            self.rules=f.read()
        require(0<len(self.rules)<65536,"filter")
        # Staged durable storage has a private path outside the namespace.
        # The worker always sees the original canonical HOME. Never rewrite bind sources.
        logical_home=home if logical_home is None else Path(logical_home)
        require(logical_home==home or (logical_home.parent==Path("/tmp") and
                re.fullmatch("h01-[a-f0-9]{32}",logical_home.name)),"logical_home")
        def destination(x):
            return str(logical_home/Path(x).relative_to(home)) if Path(x).is_relative_to(home) else x
        self.env={k:destination(v) for k,v in self.env.items()}
        location=home/"tmp"
        require(location.resolve(strict=True)==location and location.is_dir() and
                location.stat().st_uid==owner.st_uid,"tmp_root")
        if sources is not None:
            from .originals import Collection
            require(type(sources) is Collection and c.identity.name=="pisces", "source_worker")
        for index in range(count):
            stage=root(home,index)
            for path in (stage,*(stage/d for d in FOLDERS)):
                path.mkdir(mode=0o700)
                if not os.geteuid():
                    os.chown(path,owner.st_uid,owner.st_gid)
            args=execute.block_mounts(c,sealed.ROOT,True,sealed.NS if not os.geteuid()
                                     else execute.NAMESPACES,stage=stage,auxiliary=auxiliary)
            args+=["--size","16777216","--perms","1777","--tmpfs",str(location),
                   "--ro-bind",str(BASE/"sandbox/slots.py"),"/lab/one.py"]
            if sources is not None:
                # Fixed, pre-verified source directory. No live host path or
                # installation manifest reaches either the Bash or controller env.
                args+=["--ro-bind",str(sources.directory),"/lab/originals"]
            # The controller's canonical skill links refer to its own /repo.
            if str(sealed.ROOT)!="/repo":
                args+=["--perms","0755","--dir","/repo","--ro-bind",str(BASE/"skills"),"/repo/skills"]
            a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
            self.inputs.append(stack.enter_context(a))
            self.queue.register(stack.enter_context(b),selectors.EVENT_READ)
            pinned,handles=pin(args)
            self.args[b]=([destination(x) for x in pinned],handles)
        for a in self.inputs:
            fd=fcntl.fcntl(a.fileno(),fcntl.F_DUPFD_CLOEXEC,320)
            self.fds.append(fd)
            stack.callback(os.close,fd)
        stack.callback(self.close)

    def close(self):
        for p in self.live:
            sealed.stop(p)

    def start(self,peer):
        self.queue.unregister(peer)
        args,fds=self.args.pop(peer)
        with tempfile.TemporaryFile(dir="/tmp") as f:
            f.write(self.rules)
            f.seek(0)
            fd=peer.fileno()
            argv=[*args,"--chdir",self.env["SHELLM_WORKDIR"],"--seccomp",str(f.fileno()),"--",
                  *(sealed.DROP if not os.geteuid() else []),*execute.LIMITS,
                  "/usr/bin/python3","-IS","/lab/one.py",str(fd)]
            p=subprocess.Popen(argv,pass_fds=(*fds,f.fileno(),fd),stdin=subprocess.DEVNULL,
                               env=self.env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.live[p]=(peer,time.monotonic())

    def run(self,controller,until):
        while controller.poll() is None:
            require(time.monotonic()<until,"sealed_timeout")
            for proc,(peer,started) in tuple(self.live.items()):
                require(time.monotonic()-started<self.drain_seconds,"worker_drain")
                if proc.poll() is not None:
                    with contextlib.suppress(OSError):
                        peer.send(EXIT if not proc.returncode else b"failed",socket.MSG_DONTWAIT)
                    peer.close()
                    del self.live[proc]
            for item,_ in self.queue.select(.04):
                require(len(self.live)<4,"worker_overlap")
                self.start(item.fileobj)
        return controller.returncode


async def readpipe(fd,limit):
    loop=asyncio.get_running_loop()
    stream=asyncio.StreamReader()
    io,_=await loop.connect_read_pipe(lambda:asyncio.StreamReaderProtocol(stream),
                                      os.fdopen(fd,"rb",buffering=0))
    try:
        return await collect(stream,limit)
    finally:
        io.close()


class Controller:
    """Lives inside the networkless, nonroot control namespace. No slot reaches a thinker."""
    def __init__(self,home,channels):
        require(0<len(channels)<=180 and len(set(channels))==len(channels) and
                all(fd>=320 and stat.S_ISSOCK(os.fstat(fd).st_mode) for fd in channels),
                "worker_channels")
        self.pool={}
        for i,fd in enumerate(channels):
            os.set_inheritable(fd,False)
            self.pool[root(home,i)]=socket.socket(fileno=fd)
        self.offset=0
        self.completed=set()
        self.home=home

    def take(self):
        d=root(self.home,self.offset)
        require(d in self.pool and d.is_dir() and d.resolve(strict=True)==d,"worker_pool_exhausted")
        self.offset+=1
        return d

    def close(self):
        for sock in self.pool.values():
            sock.close()

    def release(self,folder,job):
        # A completed worker has no descendants or pending writes. Move only this
        # one-use copy under the owning job's temporary directory for disposal.
        if folder in self.completed:
            require(folder.parent==job.parent==self.home/"tmp" and job.name.startswith("job-")
                    and folder.is_dir() and folder.resolve(strict=True)==folder and
                    job.resolve(strict=True)==job,"scope")
            folder.rename(job/"consumed")
            self.completed.remove(folder)

    async def launch(self,job,stage,data):
        a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        result,send=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        peer=self.pool.pop(stage.root)
        name=job.rundir.name
        if not re.fullmatch(r"shellm-run\.[A-Za-z0-9]{6}",name):
            # A direct API job uses the sandbox-provided SHELLM_RUNDIR.
            # This fixed name exists only on the disposable worker tmpfs.
            name="shellm-run.direct"
        token=(uid(job.c.root)+uid(job.run)+name).encode()
        loop=asyncio.get_running_loop()
        tasks=[]
        with peer,a,b,result,send,tempfile.TemporaryFile() as f:
            for sock in (peer,a,result):
                sock.setblocking(False)
            f.write(data.encode())
            f.seek(0)
            await job.dispatch()
            out,wo=os.pipe()
            err,we=os.pipe()
            try:
                require(socket.send_fds(peer,[token],[f.fileno(),wo,we,b.fileno(),send.fileno()])
                        ==len(token),"worker_handoff")
            finally:
                os.close(wo)
                os.close(we)
                b.close()
                send.close()
            tasks=[asyncio.create_task(readpipe(v,job.output_limit)) for v in (out,err)]
            async def namespace():
                require(await loop.sock_recv(peer,64)==slots.READY,"worker_ready")
                # Only the outer supervisor confirms that every descendant exited.
                require(await loop.sock_recv(peer,64)==EXIT,"worker_exit")
                self.completed.add(stage.root)
            async def receive():
                raw=await receive_async(loop,result,slots.PACKET.size+job.final_limit)
                require(slots.PACKET.size<=len(raw)<=slots.PACKET.size+job.final_limit,"worker_reply")
                return raw
            try:
                await job.audit(started=job.j.clock())
                reply=asyncio.create_task(receive())
                tasks.extend([asyncio.create_task(namespace()),asyncio.create_task(job.serve(a)),reply])
                while any(not t.done() for t in tasks):
                    require(not job.cancelled and not job.g.controls.status("monolith"),"job_cancelled")
                    if job.g.controls.monotonic()>=job.deadline:
                        # Closing the result link requests termination. Keep the
                        # independent EXIT channel and both drains alive for proof.
                        if reply.done():
                            reply.result()
                        else:
                            reply.cancel()
                            await asyncio.gather(reply,return_exceptions=True)
                        result.close()
                        await confirm_timeout(tasks[:-1],settling_read=job.settling_read)
                    await asyncio.wait([t for t in tasks if not t.done()],timeout=.04)
                    for t in tasks:
                        if t.done() and t.exception():
                            raise t.exception()
                (text,size),(stderr,esize),_,_,raw=await asyncio.gather(*tasks)
                if job.g.controls.monotonic()>=job.deadline:
                    await confirm_timeout(tasks)
                job.sizes=dict(stdout=size,stderr=esize,truncated=max(size,esize)>job.output_limit)
            finally:
                result.close()
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks,return_exceptions=True)
        code,has_final=slots.PACKET.unpack_from(raw)
        final=public_data(raw[slots.PACKET.size:].decode()) if has_final and not code else None
        return Result(code if code>=0 else 128-code,text,stderr,final)
