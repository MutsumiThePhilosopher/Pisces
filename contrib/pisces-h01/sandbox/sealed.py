"""Pin a fixed number of disposable, isolated Bash workers for a fresh lab.

Short trials pre-mount all workers. For an extended private session only,
all bind sources are pinned as file descriptors before the first provider call.
The operator never mounts an existing identity. Workers cannot access the
supervisor's process, files, network, authorization data or provider channel.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import shutil
import tempfile
from types import SimpleNamespace

from pisces_h01.codec import require, uid
from .execute import block_env, block_mounts, filter_fd, LIMITS, NAMESPACES
from .native import BASE
from .slots import READY

ROOT = BASE.parents[1]
PERSONAL = ("wake-new", "wake-resume", "private-dialog")
LOCAL = ("local-new", "local-resume", *PERSONAL)
PROGRAM = Path("/repo/contrib/pisces-h01/deploy/sealed-lab")
BASE_ENV = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC", SHELL="/bin/bash", USER="lab")
NS = ["--unshare-uts", "--unshare-pid", "--unshare-net", "--unshare-ipc", "--unshare-cgroup-try"]
DROP = ["/usr/bin/setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
        "--bounding-set=-all", "--inh-caps=-all", "--ambient-caps=-all", "--no-new-privs"]


def controller(home, mode, fds=None, *, checkpoints=None, save=False, extended=False, wide=False):
    cmd = ["/usr/bin/bwrap", *(NS if not os.geteuid() else NAMESPACES),
           "--new-session", "--die-with-parent", "--hostname", "sealed-lab",
           "--perms", "0755", "--dir", "/usr", "--perms", "0755", "--dir", "/etc"]
    for entry in ("bin", "lib", "lib64", "share"):
        cmd += ["--ro-bind", "/usr/"+entry, "/usr/"+entry]
    if checkpoints is not None:
        require(fds is None, "no_state_in_session")
        cmd += ["--bind" if save else "--ro-bind", str(checkpoints), "/checkpoints"]
    phase = "--save" if save else ("--init" if fds is None else "--run")
    require(type(wide) is bool and (not wide or extended),"image_scope")
    if extended:
        require(mode in PERSONAL and checkpoints is not None and fds is None,"extended_private")
        phase+="-wide" if wide else "-extended"
    return [*cmd, "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
            "--dev", "/dev", "--proc", "/proc", "--ro-bind", str(ROOT), "/repo",
            "--size", "67108864", "--perms", "1777", "--tmpfs", "/tmp",
            "--bind", str(home), str(home), "--chdir", str(home),
            "--", *(DROP if not os.geteuid() else []), "/usr/bin/python3", "-IS", str(PROGRAM),
            phase, mode, *[str(n) for n in fds or ()]]


def untrusted_mounts(home, root, *, personal=False):
    identity = home / ("ids/pisces" if personal else "ids/testfish")
    # This scratch tree was created by a fixed, non-root initialization
    # program. No model or input event can run until every mount is sealed.
    c = SimpleNamespace(identity=identity, root=uid(root), work=identity/"workdir",
                        trajectories=identity/"trajectories", view=home/"private/view/projection.sqlite")
    for path in (identity, c.work, c.trajectories, c.view, identity/"chat/.chatrc"):
        require(path.resolve(strict=True) == path and path.is_relative_to(home)
                and path.stat().st_uid == home.stat().st_uid, "scratch_mount")
    require(c.view.is_file() and c.view.stat().st_nlink == 1, "projection")
    return c


def start_slot(state, c, stderr):
    from .slots import KEY
    first, second = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    state.callback(first.close)
    with second, tempfile.TemporaryFile(dir="/tmp") as filt:
        filter_fd(filt)
        args = block_mounts(c, ROOT, True, NS if not os.geteuid() else NAMESPACES)
        args += ["--size", "16777216", "--perms", "1777", "--tmpfs", str(c.identity.parents[1]/"tmp"),
                 "--ro-bind", str(BASE/"sandbox/slots.py"), "/lab/one.py",
                 "--seccomp", str(filt.fileno()), "--chdir", str(c.work), "--",
                 *(DROP if not os.geteuid() else []), *LIMITS, "/usr/bin/python3", "-IS",
                 "/lab/one.py", str(second.fileno())]
        env = block_env(c, "", "/tmp/run", -1, True)
        require(KEY not in env, "unexpected_handles")
        proc = subprocess.Popen(args, pass_fds=(filt.fileno(), second.fileno()), env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr)
        state.callback(stop, proc)
    first.settimeout(8)
    require(first.recv(64) == READY and proc.poll() is None, "sandbox_preparation")
    first.settimeout(None)
    return first


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


@contextmanager
def scratch(slot):
    if slot is None:
        with tempfile.TemporaryDirectory(prefix="h01-", dir="/tmp") as tmp:
            yield Path(tmp), None
        return
    from .vault import layout
    parent, guard = layout(slot)
    home = Path("/tmp") / ("h01-"+guard["instance"])
    # Absolute native state paths must survive a resume. A pre-existing
    # directory means a live session or an interrupted run. Never reuse it.
    home.mkdir(mode=0o700)
    try:
        yield home, parent/"checkpoints"
    finally:
        require(shutil.rmtree.avoids_symlink_attacks, "secure_cleanup")
        shutil.rmtree(home)


def trial(mode, count=4, *, stdio=False, slot=None, duration=None):
    """Only newly allocated storage. The coordinator handles no generated script."""
    require(os.uname().machine in ("x86_64", "aarch64") and
            (1 <= count <= 16 if duration is None else
             mode=="wake-resume" and stdio and 1<=count<=180 and 130<=duration<=10800),
            "architecture_or_cap")
    require(os.geteuid() or (os.getenv("INVOCATION_ID") and os.path.ismount("/tmp")
            and Path("/proc/thread-self/children").exists()), "transient_unit_required")
    os.umask(0o022)
    require((mode in LOCAL) == (slot is not None),
            "slot_mode")
    with scratch(slot) as (home, checkpoints), ExitStack() as stack:
        if os.geteuid() == 0:
            os.chown(home, 65534, 65534)
        env = dict(BASE_ENV, HOME=str(home), TMPDIR="/tmp")
        # No privileged code ever receives paths from the controller.
        from . import archive_policy, vault
        extended=bool(mode in PERSONAL and checkpoints and
                      vault.classic_limit(checkpoints.parent)==archive_policy.EXTENDED)
        wide=extended and archive_policy.image(checkpoints.parent)
        p = subprocess.run(controller(home, mode, checkpoints=checkpoints,extended=extended,wide=wide),
                           env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, timeout=120 if wide else 30)
        require(not p.returncode and len(p.stdout) == 37, "scratch_initialization")
        c = untrusted_mounts(home, p.stdout.decode().strip(), personal=mode in PERSONAL)
        if duration is None:
            channels = [start_slot(stack, c, None) for _ in range(count)]
        else:
            from .one_shot import Prepared
            workers = Prepared(stack, c, count)
            channels = workers.channels
        # Native thinkers uses 3, 4 and 5 for subscriptions. Bash also
        # allocates low descriptors while redirecting commands.
        fds = tuple(fcntl.fcntl(q.fileno(), fcntl.F_DUPFD_CLOEXEC, 64 if duration is None else 320)
                    for q in channels)
        for fd in fds:
            stack.callback(os.close, fd)
        ctl = controller(home, mode, fds)
        proc = subprocess.Popen(ctl, env=env, pass_fds=fds,
                                stdin=None if stdio else subprocess.DEVNULL)
        stack.callback(stop, proc)
        rc = proc.wait(timeout=320) if duration is None else workers.run(proc,duration)
        stack.close()
        if checkpoints is not None and not rc:
            rc = subprocess.call(controller(home, mode, checkpoints=checkpoints, save=True,extended=extended,wide=wide),
                                 env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=120 if wide else 20)
        return rc
