"""Operator-to-public-web broker. No listening services, shared cookie jar, model token or proxy."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import time

from pisces_h01 import public_read as web
from pisces_h01.codec import Rejected, canonical, fields, number, parse, require
from pisces_h01.config import private, write_private
from . import sealed, vault

BASE = Path(__file__).resolve().parents[1]
ENV = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC")


def grant(base, info):
    path = base/"public-web.json"
    if not os.path.lexists(path):
        return 0
    p = fields(parse(private(path).read_bytes(), 512), ("instance", "reads"))
    require(p["instance"] == info["instance"], "slot_mismatch")
    return number(p["reads"], 1, web.MAX_READS, integer=True)


def configure(slot, op):
    base, info = vault.layout(slot)
    policy = base/"public-web.json"
    if op == "--disable":
        # Revocation must remain possible even when the writer owns the slot.
        if os.path.lexists(policy):
            private(policy).unlink()
            vault.sync_dir(base)
    elif op == "--enable":
        require(os.geteuid() == 0, "trusted_operator")
        with vault.locked(slot, None):
            from .shelf import draft_metadata
            draft_metadata(base)
            require(not (base/"incomplete").exists(), "inspect_interruption")
            write_private(policy, canonical(dict(instance=info["instance"], reads=web.MAX_READS)).encode())
            vault.sync_dir(base)
    else:
        require(op == "--status", "usage")
    return dict(public_reads_per_session=grant(base, info), direct_network=False, started=False)


def command():
    # No home, /proc, X socket, runtime directory, named IPC, auth file, notes or history.
    args = ["/usr/bin/bwrap", "--unshare-pid", "--unshare-uts", "--unshare-ipc", "--new-session",
            "--die-with-parent", "--hostname", "public-read"]
    for directory in ("/usr", "/etc", "/etc/ssl", "/etc/ssl/certs", "/app", "/app/worker", "/app/worker/sandbox"):
        args.extend(["--perms", "0755", "--dir", directory])
    for path in ("/usr/bin", "/usr/lib", "/usr/lib64", "/etc/resolv.conf",
                 "/etc/ssl/certs/ca-certificates.crt"):
        args += ["--ro-bind", str(Path(path).resolve(strict=True)), path]
    args += ["--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--dev", "/dev", "--ro-bind", str(BASE/"pisces_h01"), "/app/worker/pisces_h01",
             "--ro-bind", str(BASE/"sandbox/web_worker.py"), "/app/worker/sandbox/web_worker.py",
             "--chdir", "/app/worker", "--", *sealed.DROP,
             "/usr/bin/prlimit", "--core=0", "--fsize=0", "--as=201326592", "--cpu=3", "--nofile=32",
             "/usr/bin/python3", "-ISB", "/app/worker/sandbox/web_worker.py"]
    return args


def run_worker(req):
    require(os.geteuid() == 0, "operator_host")
    data = canonical(web.validate(req)).encode()
    require(len(data) <= 2048, "read_request")
    try:
        p = subprocess.run(command(), env=ENV, input=data, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=7)
        if p.returncode:
            return web.failure("timeout" if abs(p.returncode) in (signal.SIGALRM, 128+signal.SIGALRM)
                               else "unreachable")
        return web.result(parse(p.stdout, web.MAX_RESPONSE))
    except subprocess.TimeoutExpired:
        return web.failure("timeout")
    except (Rejected, OSError):
        return web.failure("denied")


class Reads:
    """Per-invocation cap, also enforced outside the networkless controller."""
    def __init__(self, location, started, *, live, trial=False, duration=270):
        self.base, self.info = vault.layout(location)
        self.started = started
        self.duration = number(duration,130,10800,integer=True)
        self.trial = trial
        self.limit = (web.MAX_READS if trial else grant(self.base, self.info) if live else 0)
        self.seen = set()

    def available(self):
        folder = self.base.parent/(self.base.name+".interval")
        return (not (folder/"stop").exists() and not (folder/"pause").exists() and
                (self.trial or grant(self.base, self.info) == self.limit) and
                time.monotonic()-self.started < self.duration-10)

    def perform(self, obj):
        fields(obj, ("index", "request"))
        index = number(obj["index"], 0, self.limit-1, integer=True)
        require(index not in self.seen, "spent_read")
        self.seen.add(index)
        try:
            req = web.validate(obj["request"])
            if self.available():
                packet = run_worker(req)
                if self.available():
                    return packet
        except (Rejected, OSError):
            pass
        return web.failure("denied")
