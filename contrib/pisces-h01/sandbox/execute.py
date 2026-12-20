"""Per-block, fail-closed lab containment for the pinned native Bash executor.

The existing append descriptor also accepts a typed, budgeted public read
only when separately authorized. The log and view
are read-only, output and work files are scoped to one disposable identity.
There is no listener, shell on the host, path parameter, credential or daemon.
"""
from __future__ import annotations

import ctypes as C
import errno
import os
from pathlib import Path
import selectors
import socket
import stat
import subprocess
import sys
import tempfile
import uuid

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pisces_h01 import budget, events
from pisces_h01.adapter import append, plain_file
from pisces_h01.channel import BLOCK_FRAME, MAX_REQUEST
from pisces_h01.codec import (Fault, Rejected, canonical, fields, one, parse, public_data,
                              require, uid)
from pisces_h01.config import Control, private, write_private
from pisces_h01.runtime import session
from pisces_h01.store import connect

BASE = Path(__file__).resolve().parents[1]


def filter_fd(file):
    """In addition to bwrap's private namespaces, restrict writes to plain files and directories."""
    lib = C.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = C.c_void_p
    ctx = C.c_void_p(lib.seccomp_init(C.c_uint32(0x7fff0000)))  # SCMP_ACT_ALLOW
    require(ctx.value, "filter")
    try:
        # Keep the one inherited, connected append fd. No new sockets, mount
        # operations, links or device nodes, including via async io_uring.
        for syscall in ("socket socketpair mount umount2 pivot_root open_tree move_mount fsopen "
                        "io_uring_setup io_uring_enter io_uring_register symlink symlinkat link "
                        "linkat mknod mknodat ptrace process_vm_readv process_vm_writev "
                        "unshare setns bpf keyctl add_key request_key perf_event_open pidfd_getfd "
                        "open_by_handle_at").split():
            nr = lib.seccomp_syscall_resolve_name(syscall.encode())
            if nr >= 0:
                require(lib.seccomp_rule_add(ctx, C.c_uint32(0x50000 | errno.EPERM), nr, 0) == 0,
                        "filter_rule")
        # A pre-mounted worker, like normal bwrap --disable-userns, may
        # never create a new user namespace. glibc retries clone on ENOSYS.
        # Do not let a clone3 pointer hide flags from the syscall filter.
        if os.uname().machine in ("x86_64", "aarch64"):
            class Cmp(C.Structure):
                _fields_ = (("arg", C.c_uint), ("op", C.c_int),
                            ("a", C.c_uint64), ("b", C.c_uint64))
            nr = lib.seccomp_syscall_resolve_name(b"clone")
            check = Cmp(0, 7, 0x10000000, 0x10000000)  # SCMP_CMP_MASKED_EQ, CLONE_NEWUSER
            require(nr >= 0 and lib.seccomp_rule_add_array(ctx, C.c_uint32(0x50000 | errno.EPERM),
                    nr, 1, C.byref(check)) == 0, "filter_clone")
            nr = lib.seccomp_syscall_resolve_name(b"clone3")
            require(nr >= 0 and lib.seccomp_rule_add(ctx, C.c_uint32(0x50000 | errno.ENOSYS),
                    nr, 0) == 0, "filter_clone3")
        require(lib.seccomp_export_bpf(ctx, file.fileno()) == 0, "filter_export")
        file.seek(0)
    finally:
        lib.seccomp_release(ctx)


def _local_message(row, c, run, repo):
    """Local-only synthetic addresses. No host bridge, delivery, or implicit permission."""
    peers = c.directory / "synthetic-peers.json"
    require(peers.exists() and not c.cfg["external_delivery_enabled"] and
            c.cfg["identity_scope"] == "informed_test", "no_transport")
    acl = parse(private(peers).read_bytes())
    fields(row, ["type", "content", "to", "from", "source"], ["reply_to"])
    require(row["from"] == c.identity.name and row["source"] == "chat"
            and isinstance(row["content"], str) and 1 <= len(row["content"]) <= 1500,
            "chat_origin")
    if "reply_to" in row:
        uid(row["reply_to"])
    target = row["to"]
    require(isinstance(target, str) and target.startswith("sim-") and target in acl, "not_simulated")
    allowed = acl[target] is True
    data = dict(row if allowed else {"type": "policy-refusal", "source": "lab",
                "to": target, "content": "Local contact declined."},
                step_id=str(uuid.uuid4()), run_id=run, simulated=True)
    step = append(c.trajectories, c.root, data, binary=repo / "bin/traj")
    require(allowed, "contact_refused")
    return step


def _submit(raw, c, run, repo, enabled, *, fence=lambda: None, wide=False):
    cap = budget.snapshot(c.directory)
    require(cap and not cap["paused"] and not cap["expired"], "paused")
    row = public_data(parse(raw, BLOCK_FRAME if wide else MAX_REQUEST))
    require(isinstance(row, dict), "append")
    if row.get("type") == "message":
        return _local_message(row, c, run, repo)
    if row.get("type") == "slack-draft":
        require(enabled, "disabled")
        from sandbox.slack_native import propose_draft
        return propose_draft(row,c,run,repo)
    if row.get("type") == "h01.request":
        require(enabled, "disabled")
        # No raw access to the identity, key or signer. This is the same
        # proposal validation as the operator's client, anchored to this run.
        req = events.read_request({**row, "ts": "unused"}, c.root)
        with session(c, timeout=.5) as r:
            require(r.sync(), "backlog")
            require(r.store.ref(run)["kind"] == "shellm-run", "invalid_run")
            existing = r.db.execute("SELECT kind FROM steps WHERE id=?", (req["step_id"],)).fetchone()
            require(not existing or existing[0] == "h01.request", "request_collision")
            refs = list(dict.fromkeys([run, *req["refs"]]))
            fence()
            return r.propose(req["op"], req["data"], refs, req["step_id"])
    fields(row, ["type", "content"], ["source"])
    require(row.get("source", "monolith") == "monolith", "native_source")
    one(row["type"], ("idle", "thought", "action", "observation"), "native_type")
    require(isinstance(row["content"], str) and len(row["content"].encode()) <= (BLOCK_FRAME//2 if wide else 8192), "content")
    data = dict(row, step_id=str(uuid.uuid4()), run_id=run, source="monolith")
    fence()
    return append(c.trajectories, c.root, data, binary=repo / "bin/traj")


def _supervise(proc, sock, c, run, repo, enabled):
    # No address, credentials, arbitrary forwarding, or general network socket.
    count, reads = 0, 0
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        while proc.poll() is None:
            if not selector.select(.1):
                continue
            raw = sock.recv(MAX_REQUEST + 1)
            if not raw:
                break
            count += 1
            try:
                require(count <= 16, "per_block_limit")
                row = parse(raw, MAX_REQUEST)
                if type(row) is dict and row.get("type") == "public.read":
                    from sandbox.public_io import call
                    reads += 1
                    require(reads <= 2 and len(raw) <= 2048, "per_block_web_limit")
                    reply = call(c, run, row, enabled)
                    reply["block_remaining"] = min(2-reads,reply["remaining"])
                else:
                    reply = {"id": _submit(raw, c, run, repo, enabled)}
            except Rejected as e:
                reply = {"refused": str(e)}
            except Exception:
                reply = {"refused": "unavailable"}
            try:
                sock.sendall(canonical(reply).encode())
            except OSError:
                break
    return proc.wait()


NAMESPACES = ["--unshare-all", "--unshare-user", "--disable-userns", "--cap-drop", "ALL"]
LIMITS = ["/usr/bin/prlimit", "--fsize=8388608", "--as=536870912", "--nofile=128",
          "--nproc=128", "--cpu=15", "--core=0"]


def block_mounts(c, repo, enabled, ns, *, stage=None, auxiliary=False):
    args = ["/usr/bin/bwrap", *ns, "--new-session", "--die-with-parent",
            "--perms", "0755", "--dir", "/usr", "--perms", "0755", "--dir", "/lab",
            "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
            "--ro-bind", "/usr/lib64", "/usr/lib64", "--ro-bind", "/usr/share", "/usr/share",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
            "--size", str(32*1024**2), "--perms", "1777", "--tmpfs", "/tmp"]
    # Older bwrap creates implicit parents with 0700. A separate mount
    # owner must make traversable *empty* parents for the final uid.
    parents = {"/home", "/home/lab", "/lab/read", "/lab/bin", "/lab/client",
               "/etc", "/etc/alternatives", str(repo), str(c.identity)}
    for path in (repo, c.identity):
        parents.update(str(s) for s in path.parents if str(s) not in ("/", "/tmp"))
    for path in sorted(parents, key=lambda x: (x.count("/"), x)):
        args += ["--perms", "0755", "--dir", path]
    args += ["--ro-bind", str(repo / "bin/traj"), "/lab/read/traj",
            "--ro-bind", str(BASE / "sandbox/traj"), "/lab/bin/traj",
            "--ro-bind", str(BASE / "pisces_h01"), "/lab/client/pisces_h01",
            "--ro-bind", str(c.trajectories), str(c.trajectories),
            "--ro-bind", str(c.identity / "chat/.chatrc"), "/lab/from",
            "--ro-bind", str((BASE if enabled else repo) / "skills"), str(repo / "skills")]
    for tool in ("mem", "skills", "context", "chat", "recap"):
        args += ["--ro-bind", str(repo / "bin" / tool), "/lab/bin/" + tool]
    # Debian's /usr/bin/awk is an absolute symlink. Rebuild only this
    # particular alternative from the existing trusted executable mount.
    awk = Path("/usr/bin/awk")
    if awk.is_symlink() and awk.readlink() == Path("/etc/alternatives/awk"):
        real = awk.resolve(strict=True)
        require(real.parent == Path("/usr/bin"), "unexpected_awk")
        args += ["--symlink", str(real), "/etc/alternatives/awk"]
    for folder in ("workdir", "memories", "skills", "kernel"):
        path = c.identity / folder
        require(path.resolve(strict=True) == path and path.is_dir(), "identity_mount")
        source = stage/folder if stage and folder != "kernel" else path
        args += ["--ro-bind" if folder == "kernel" else "--bind", str(source), str(path)]
    if stage:
        args += ["--ro-bind", str(BASE/"sandbox/job-tool"), "/lab/bin/continuity"]
        if auxiliary:
            args += ["--ro-bind", str(BASE/"sandbox/job-tool"), "/lab/bin/llm"]
    if enabled and c.view.is_file():
        args += ["--ro-bind", str(BASE / "bin"), "/lab/client/bin",
                 "--ro-bind", str(c.view.parent), "/lab/view"]
        if c.identity.name == "pisces":
            shelf = c.identity/"library"
            require(shelf.resolve(strict=True) == shelf and shelf.is_dir(), "library_mount")
            args += ["--ro-bind", str(shelf), "/lab/library",
                     "--bind", str(stage/"workdir" if stage else c.work), "/lab/notes"]
    return args


def block_env(c, run, rundir, append_fd, enabled):
    env = {"HOME": "/home/lab", "PATH": "/lab/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "TZ": "UTC",
           "SHELL": "/bin/bash", "USER": "lab", "TMPDIR": "/tmp", "SHELLM_ENV": "local",
           "SHELLM_WORKDIR": str(c.work), "SHELLM_RUNDIR": str(rundir), "SHELLM_RUN_STEP_ID": run,
           "HEADLONG_H01_APPEND_FD": str(append_fd), "TRAJ_DIR": str(c.trajectories),
           "TRAJ_ID": c.root, "ROOT_TRAJ_ID": c.root, "IDENTITY_NAME": c.identity.name,
           "IDENTITY_DIR": str(c.identity), "MEM_DIR": str(c.identity / "memories"),
           "SKILLS_DIR": str(c.identity / "skills"), "SKILLS_KERNEL_DIR": str(c.identity / "kernel")}
    if enabled:
        env.update(HEADLONG_H01_REFERENCE="1")
    if enabled and c.view.is_file():
        env.update(HEADLONG_H01_VIEW="/lab/view/projection.sqlite", PATH="/lab/client/bin:"+env["PATH"])
    env["CHATRC"] = "/lab/from"
    return env


def _base_command(c, repo, run, rundir, output, script_fd, seccomp_fd, append_fd, enabled):
    args = block_mounts(c, repo, enabled, NAMESPACES)
    env = block_env(c, run, rundir, append_fd, enabled)
    args += ["--bind", str(output), str(rundir), "--ro-bind-data", str(script_fd), "/lab/command",
             "--seccomp", str(seccomp_fd), "--chdir", str(c.work), "--", *LIMITS,
             "/bin/bash", "-e", "/lab/command"]
    return args, env


def run_block():
    c = Control(os.environ["HEADLONG_H01_CONTROL"])
    c.check_identity()
    run = uid(os.environ["SHELLM_RUN_STEP_ID"])
    repo = Path(os.environ["HEADLONG_H01_LAB_REPO"]).resolve(strict=True)
    rundir = Path(os.environ["SHELLM_RUNDIR"]).resolve(strict=True)
    require(rundir.name.startswith("shellm-run.") and rundir.is_relative_to(Path(os.environ["HOME"])),
            "run_dir")
    enabled = c.cfg["h01_enabled"]
    caps = budget.snapshot(c.directory)
    require(caps and not caps["expired"] and not caps["paused"], "gate")
    if enabled and c.view.exists():
        from pisces_h01.experience import quarantined
        db = connect(c.view, read_only=True)
        try:
            require(not quarantined(db), "identity_quarantined")
        finally:
            db.close()
    with tempfile.TemporaryFile() as script, tempfile.TemporaryFile() as seccomp, \
            tempfile.TemporaryDirectory() as output:
        data = sys.stdin.buffer.read(2*1024*1024+1)
        require(0 < len(data) <= 2*1024*1024, "block_size")
        if os.environ.get("HEADLONG_H01_MANAGED") == "2":
            from pisces_h01.continuity.transport import request
            result = fields(request("execute", dict(run=run, rundir=str(rundir), script=data.decode())),
                            ("rc", "stdout", "stderr", "final"))
            if result["final"]:
                write_private(rundir/"final", public_data(result["final"]).encode())
            sys.stdout.write(result["stdout"])
            sys.stderr.write(result["stderr"])
            return result["rc"]
        script.write(data)
        script.seek(0)
        filter_fd(seccomp)
        host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with host, child:
            fds = (script.fileno(), seccomp.fileno(), child.fileno())
            if "HEADLONG_H01_LAB_SLOTS" in os.environ:
                from sandbox.slots import dispatch
                block = dispatch(c, run, rundir, script, child, output, enabled)
            else:
                args, env = _base_command(c, repo, run, rundir, output, *fds, enabled)
                block = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, pass_fds=fds)
            with block as proc:
                child.close()
                rc = _supervise(proc, host, c, run, repo, enabled)
        final = Path(output) / "final"
        if final.exists():
            with plain_file(final) as stream:
                raw = stream.read(65537)
            require(len(raw) <= 65536, "final_size")
            public_data(raw.decode())
            write_private(rundir / "final", raw)
        return rc


if __name__ == "__main__":
    try:
        sys.exit(run_block())
    except (Rejected, Fault) as e:
        print("Isolated lab refused", str(e), file=sys.stderr)
    except Exception as e:
        print("Isolated lab failed", type(e).__name__, file=sys.stderr)
    sys.exit(126)
