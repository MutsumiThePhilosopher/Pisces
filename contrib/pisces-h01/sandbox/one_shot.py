"""One fresh sandbox per requested block, inside a finite private session.

There is one preallocated datagram channel per block. Only the regular
unprivileged slot worker can receive the script, reply pipe and append fd.
The mount supervisor polls for readiness only. It never reads a packet or
accepts a path, option or descriptor from a running controller or model.
"""
import os
from pathlib import Path
import selectors
import socket
import stat
import subprocess
import tempfile
import time

from pisces_h01.codec import require
from . import sealed
from .execute import block_env, block_mounts, filter_fd, LIMITS, NAMESPACES
from .native import BASE


def pin(stack, args):
    """Hold the original mount inodes, including the writable directory roots."""
    result=list(args)
    handles=[]
    for i, opt in enumerate(args):
        if opt not in ("--ro-bind","--bind"):
            continue
        source=Path(args[i+1])
        require(source.is_absolute() and source.resolve(strict=True)==source,"mount_path")
        fd=os.open(source,os.O_PATH|os.O_NOFOLLOW|os.O_CLOEXEC)
        stack.callback(os.close,fd)
        kind=os.fstat(fd).st_mode
        require(stat.S_ISDIR(kind) or (opt=="--ro-bind" and stat.S_ISREG(kind)), "mount_object")
        handles.append(fd)
        result[i:i+2]=[opt+"-fd",str(fd)]
    require(handles and not any(opt in result for opt in ("--ro-bind","--bind")),"unbound_source")
    return result,tuple(handles)


class Prepared:
    def __init__(self,stack,c,count):
        require(c.identity.name=="pisces" and 1<=count<=180,"session_scope")
        args=block_mounts(c,sealed.ROOT,True,sealed.NS if not os.geteuid() else NAMESPACES)
        args+=["--size","16777216","--perms","1777","--tmpfs",str(c.identity.parents[1]/"tmp"),
               "--ro-bind",str(BASE/"sandbox/slots.py"),"/lab/one.py"]
        self.args,self.fds=pin(stack,args)
        self.args+=["--chdir",str(c.work)]
        self.env=block_env(c,"","/tmp/run",-1,True)
        self.queue=stack.enter_context(selectors.DefaultSelector())
        self.channels=[]
        for _ in range(count):
            a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
            self.channels.append(stack.enter_context(a))
            # Separate filter offsets avoid reusing a shared, advanced file position.
            self.queue.register(stack.enter_context(b),selectors.EVENT_READ)
        # Export once. The filter is constant, never supplied by the controller.
        with tempfile.TemporaryFile(dir="/tmp") as f:
            filter_fd(f)
            self.rules=f.read()
        require(0<len(self.rules)<65536,"filter")
        self.children=[]
        stack.callback(self.close)

    def close(self):
        for p in self.children:
            sealed.stop(p)

    def launch(self,channel):
        # The descriptor identity and the whole command were fixed before
        # the controller ran. Each endpoint is consumed even on failure.
        self.queue.unregister(channel)
        fd=channel.fileno()
        with tempfile.TemporaryFile(dir="/tmp") as f:
            f.write(self.rules)
            f.seek(0)
            args=[*self.args,"--seccomp",str(f.fileno()),"--",
                  *(sealed.DROP if not os.geteuid() else []),*LIMITS,
                  "/usr/bin/python3","-IS","/lab/one.py",str(fd)]
            p=subprocess.Popen(args,pass_fds=(*self.fds,f.fileno(),fd),env=self.env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            self.children.append(p)
        channel.close()

    def run(self,controller,duration):
        until=time.monotonic()+duration
        while controller.poll() is None:
            require(time.monotonic()<until,"session_timeout")
            for entry,_ in self.queue.select(.15):
                self.children[:]=[p for p in self.children if p.poll() is None]
                require(len(self.children)<4,"overlap")
                self.launch(entry.fileobj)
        return controller.returncode
