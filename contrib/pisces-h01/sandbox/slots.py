"""One *already isolated*, unprivileged Bash process per generated block.

For operators with a pre-mounted lab only. No listener and no privileged
receiver. The deployment supervisor fixes all mounts before any model input.
The only channel here is the anonymous equivalent of the normal bwrap exec,
its stdout, stderr, status, FINAL and the existing, narrow append descriptor.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import select
import socket
import stat
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True
if __name__ == "__main__":
    sys.path.insert(0, "/lab/client")
from pisces_h01.adapter import plain_file
from pisces_h01.channel import receive, send as send_frame, worker_seconds
from pisces_h01.codec import Fault, require, uid
from pisces_h01.config import write_private

KEY = "HEADLONG_H01_LAB_SLOTS"
READY = b"sealed-v1"
PACKET = struct.Struct("!i?")


def attach(native, ids):
    """Only trusted, synthetic launchers can hand off pre-opened sockets."""
    require(1 <= len(ids) <= (180 if native.name=="pisces" else 16)
            and len(set(ids)) == len(ids), "slots")
    for fd in ids:
        require(fd > 2 and stat.S_ISSOCK(os.fstat(fd).st_mode), "slot_fd")
    native.lab_fds = tuple(ids)
    native.env[KEY] = ",".join(str(fd) for fd in ids)


class RemoteBlock:
    """Popen subset consumed by the ordinary append supervisor."""

    def __init__(self, link, output):
        self.link, self.output, self.code = link, Path(output), None
        self.end = time.monotonic() + 17

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.link.close()

    def poll(self):
        if self.code is None:
            remain = self.end - time.monotonic()
            require(remain > 0, "block_timeout")
            if select.select([self.link], [], [], 0)[0]:
                return self.wait()
        return self.code

    def wait(self):
        if self.code is None:
            require(select.select([self.link], [], [], max(0, self.end - time.monotonic()))[0],
                    "block_timeout")
            data = receive(self.link,65536+PACKET.size)
            require(PACKET.size <= len(data) <= 65536 + PACKET.size, "worker_lost")
            self.code, present = PACKET.unpack_from(data)
            if present:
                write_private(self.output / "final", data[PACKET.size:])
        return self.code


def dispatch(c, run, rundir, script, child, output, enabled):
    require(enabled and c.view.is_file(), "inactive")
    require(rundir.parent == c.identity.parents[1] / "tmp" and
            re.fullmatch(r"shellm-run\.[A-Za-z0-9]{6}", rundir.name), "local_run_name")
    slots = [int(x) for x in os.environ[KEY].split(",")]
    require(1 <= len(slots) <= (180 if c.identity.name=="pisces" else 16), "slot_count")
    for index, fd in enumerate(slots):
        try:
            # Consumed even after a crash. Never reuse a namespace.
            write_private(c.directory / f"slot.{index}", b"")
        except FileExistsError:
            continue
        require(fd > 2 and stat.S_ISSOCK(os.fstat(fd).st_mode), "missing_slot")
        result, send = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            with socket.socket(fileno=os.dup(fd)) as handle, send:
                require(handle.type == socket.SOCK_SEQPACKET, "worker_channel")
                data = (uid(c.root) + uid(run) + rundir.name).encode()
                require(socket.send_fds(handle, [data], [script.fileno(), 1, 2, child.fileno(),
                                                          send.fileno()]) == len(data), "handoff")
            return RemoteBlock(result, output)
        except BaseException:
            result.close()
            raise
    raise Fault("isolation_slots_exhausted")


def confinement():
    state = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    require(os.geteuid() and os.getegid() and state["NoNewPrivs"].strip() == "1"
            and state["Seccomp"].strip() == "2"
            and all(int(state[k], 16) == 0 for k in ("CapEff", "CapPrm", "CapAmb")),
            "worker_privilege")
    require(Path.cwd() == Path(os.environ["SHELLM_WORKDIR"]) and
            not Path("/repo/bin/llm").exists() and not Path("/lab/client/admin").exists()
            and not Path(os.environ["HOME"]).is_relative_to(Path.cwd()), "worker_scope")
    try:
        socket.socket()
    except PermissionError:
        return
    raise Fault("worker_network")


def worker(fd):
    """Inside the inner PID, mount, IPC, UTS and network namespaces only."""
    # No inherited mount descriptor may reach any script. Close everything
    # except the one-shot channel and standard streams before the handshake.
    for opened in os.listdir("/proc/self/fd"):
        n = int(opened)
        if n > 2 and n != fd:
            try:
                os.close(n)
            except OSError:
                pass
    os.umask(0o077)
    confinement()
    with socket.socket(fileno=fd) as channel:
        channel.sendall(READY)
        channel.settimeout(360)
        data, fds, flags, _ = socket.recv_fds(channel, 96, 5)
    if not data:
        return
    require(len(data) == 89 and len(fds) == 5 and not flags, "dispatch")
    root, run = uid(data[:36].decode()), uid(data[36:72].decode())
    basename = data[72:].decode()
    require(re.fullmatch(r"shellm-run\.[A-Za-z0-9]{6}", basename), "local_run_name")
    require(root == os.environ["ROOT_TRAJ_ID"], "identity")
    script, out, err, append, reply = fds
    env = dict(os.environ, HEADLONG_H01_APPEND_FD=str(append), SHELLM_RUN_STEP_ID=run)
    # shellm embeds the absolute path of FINAL in its wrapper. Re-create
    # that *name* on private tmpfs. The control directory is never mounted.
    outdir = Path(env["IDENTITY_DIR"]).parents[1] / "tmp" / basename
    env["SHELLM_RUNDIR"] = str(outdir)
    require(stat.S_ISSOCK(os.fstat(append).st_mode), "worker_binding")
    outdir.mkdir(mode=0o700)
    with os.fdopen(script, "rb") as f:
        content = f.read(2*1024*1024+1)
    require(0 < len(content) <= 2*1024*1024, "block_size")
    write_private(Path("/tmp/command"), content)
    # Read the launcher's bound before the untrusted child exists. The result
    # link still closes at the earlier controller deadline or cancellation.
    limit = worker_seconds()
    with socket.socket(fileno=reply) as link:
        child = subprocess.Popen(["/bin/bash", "-e", "/tmp/command"], env=env, stdout=out, stderr=err,
                                 stdin=subprocess.DEVNULL, pass_fds=(append,), start_new_session=True)
        for fd in (append, out, err):
            os.close(fd)
        try:
            end = time.monotonic() + limit
            while child.poll() is None:
                if select.select([link], [], [], .045)[0] or time.monotonic() >= end:
                    child.kill()
                    child.wait(timeout=1)
                    return
            final = outdir / "final"
            payload = None
            if final.exists():
                with plain_file(final) as stream:
                    payload = stream.read(2*1024**2+1)
                require(len(payload) <= 2*1024**2, "final_size")
            send_frame(link,PACKET.pack(child.returncode, payload is not None) + (payload or b""))
        finally:
            if child.poll() is None:
                child.kill()
            # bwrap's PID namespace reaper also terminates all descendants.


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]))
    except Exception as exc:
        print("Isolated worker refused", type(exc).__name__, file=sys.stderr)
        sys.exit(126)
