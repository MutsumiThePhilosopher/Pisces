"""Kernel-enforced, process-wide deny-default syscall policy for numerical readout.
No filesystem, process discovery, process creation, device access, or networking.
Only three pre-existing anonymous stdio pipes, anonymous memory, signal handling,
time and thread synchronization remain. Import dependencies before sealing.
"""
from __future__ import annotations
import ctypes as C, errno, os, sys, socket

SCMP_ACT_ALLOW = 0x7fff0000
SCMP_ACT_ERRNO = 0x00050000 | errno.EPERM
SCMP_CMP_EQ = 4
SCMP_CMP_MASKED_EQ = 7
SCMP_FLTATR_CTL_TSYNC = 4
MAP_ANONYMOUS = 0x20

class Cmp(C.Structure):
    _fields_ = [("arg", C.c_uint), ("op", C.c_int), ("datum_a", C.c_uint64), ("datum_b", C.c_uint64)]

# No fcntl, dup, socket, ioctl, getdents, openat, exec, mknod, fork,
# ptrace, process_vm*, pidfd*, io_uring*, memfd_create, shmat, or fs calls.
BASE = "exit exit_group brk mprotect munmap mremap madvise futex futex_waitv rt_sigaction rt_sigprocmask rt_sigreturn clock_gettime clock_nanosleep nanosleep sched_yield getpid gettid getrandom close sigaltstack getrusage sched_getcpu getcpu".split()

def boot_network_guard() -> dict:
    """Prevent network from the fixed-model bootstrap, prior to loading model data."""
    lib=C.CDLL("libseccomp.so.2",use_errno=True)
    lib.seccomp_init.argtypes=[C.c_uint32];lib.seccomp_init.restype=C.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[C.c_char_p];lib.seccomp_syscall_resolve_name.restype=C.c_int
    lib.seccomp_rule_add_array.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint,C.POINTER(Cmp)];lib.seccomp_rule_add_array.restype=C.c_int
    lib.seccomp_attr_set.argtypes=[C.c_void_p,C.c_int,C.c_uint32];lib.seccomp_attr_set.restype=C.c_int
    lib.seccomp_load.argtypes=[C.c_void_p];lib.seccomp_load.restype=C.c_int
    lib.seccomp_release.argtypes=[C.c_void_p];lib.seccomp_release.restype=None
    ctx=lib.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx: raise RuntimeError("bootstrap network filter unavailable")
    names=[]
    try:
        if lib.seccomp_attr_set(ctx,SCMP_FLTATR_CTL_TSYNC,1)!=0:
            raise RuntimeError("bootstrap TSYNC unavailable")
        for name in "socket socketpair connect accept accept4 bind listen sendto sendmsg sendmmsg recvfrom recvmsg recvmmsg getsockopt setsockopt shutdown getpeername getsockname socketcall io_uring_setup io_uring_enter io_uring_register".split():
            nr=lib.seccomp_syscall_resolve_name(name.encode())
            if nr<0: continue
            if lib.seccomp_rule_add_array(ctx,SCMP_ACT_ERRNO,nr,0,None)!=0:
                raise RuntimeError("bootstrap network rule unavailable: "+name)
            names.append(name)
        if lib.seccomp_load(ctx)!=0: raise RuntimeError("bootstrap network guard failed")
    finally:lib.seccomp_release(ctx)
    return {"policy":"network blocked during model bootstrap","tsync":True,"denied":names}

def seal() -> dict:
    lib = C.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes=[C.c_uint32]; lib.seccomp_init.restype=C.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[C.c_char_p]; lib.seccomp_syscall_resolve_name.restype=C.c_int
    lib.seccomp_rule_add_array.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint,C.POINTER(Cmp)]; lib.seccomp_rule_add_array.restype=C.c_int
    lib.seccomp_attr_set.argtypes=[C.c_void_p,C.c_int,C.c_uint32]; lib.seccomp_attr_set.restype=C.c_int
    lib.seccomp_load.argtypes=[C.c_void_p]; lib.seccomp_load.restype=C.c_int
    lib.seccomp_release.argtypes=[C.c_void_p];lib.seccomp_release.restype=None
    ctx = lib.seccomp_init(SCMP_ACT_ERRNO)
    if not ctx:
        raise RuntimeError("cannot create seccomp filter")
    rules=[]
    def allow(name, *comparisons, optional=False):
        nr=lib.seccomp_syscall_resolve_name(name.encode("ascii"))
        if nr < 0:
            if optional: return
            raise RuntimeError("syscall unavailable: " + name)
        cmp_arr=(Cmp*len(comparisons))(*comparisons) if comparisons else None
        rc=lib.seccomp_rule_add_array(ctx,SCMP_ACT_ALLOW,nr,len(comparisons),cmp_arr)
        if rc:
            raise RuntimeError(f"rule failed: {name} rc={rc}")
        rules.append(name)
    try:
        if lib.seccomp_attr_set(ctx,SCMP_FLTATR_CTL_TSYNC,1) != 0:
            raise RuntimeError("seccomp thread synchronization unsupported; fail closed")
        for name in BASE:
            allow(name,optional=True)
        for name in ("read","readv"):
            allow(name,Cmp(0,SCMP_CMP_EQ,0,0),optional=True)
        for name in ("write","writev"):
            for fd in (1,2):
                allow(name,Cmp(0,SCMP_CMP_EQ,fd,0),optional=True)
        # ndarray allocations need only anonymous mappings.
        allow("mmap",Cmp(3,SCMP_CMP_MASKED_EQ,MAP_ANONYMOUS,MAP_ANONYMOUS))
        # Check only known pipes (close any unforeseen inherited descriptor).
        fds=[]
        for x in os.listdir("/proc/self/fd"):
            fd=int(x)
            if fd > 2:
                try: os.fstat(fd)
                except OSError: continue
                fds.append(fd)
        if fds: raise RuntimeError(f"unapproved preopened descriptors: {fds}")
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("failed to install process-wide seccomp; fail closed")
    finally:
        lib.seccomp_release(ctx)
    return {"policy":"linux-libseccomp-deny-default", "tsync":True,"syscalls":sorted(set(rules)),"fds":[0,1,2], "open_files_after_seal":False,"network_after_seal":False}

def denied_probes() -> dict:
    libc=C.CDLL(None,use_errno=True)
    libc.open.argtypes=[C.c_char_p,C.c_int];libc.open.restype=C.c_int
    libc.socket.argtypes=[C.c_int,C.c_int,C.c_int];libc.socket.restype=C.c_int
    results={}
    for name,fn in (("native_open",lambda:libc.open(b"/proc/self/maps",0)),
                   ("native_socket",lambda:libc.socket(2,1,0)),
                   ("native_dup_stdin",lambda:libc.dup(0))):
        C.set_errno(0); rc=fn(); err=C.get_errno()
        if rc >= 0:
            os.close(rc)
            raise RuntimeError("policy failed: "+name)
        if err != errno.EPERM: raise RuntimeError(f"unexpected {name} errno {err}")
        results[name]={"rc":rc,"errno":err}
    for name,fn in (("python_open",lambda:open("/proc/self/maps","rb")),
                   ("python_socket",lambda:socket.socket(socket.AF_INET,socket.SOCK_STREAM))):
        try: v=fn()
        except OSError as e:
            if e.errno != errno.EPERM: raise
            results[name]={"blocked":True,"errno":e.errno}
        else:
            v.close(); raise RuntimeError("policy failed: "+name)
    return results
