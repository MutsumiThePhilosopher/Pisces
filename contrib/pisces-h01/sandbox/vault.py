"""Explicit one-user foreground sessions. Single-writer snapshots of the native HOME.

No listening socket or scheduler. The generator only gets the same scratch
mounts as sealed-lab. Older checkpoints are never mounted in a running mind.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import secrets
import stat

from pisces_h01 import ALGORITHM, budget
from pisces_h01.codec import (Fault, canonical, fields, number, parse, public_data, require, uid)
from pisces_h01.config import Control, private, write_private
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import state_digest
from .native import Native

ROOT = Path("/var/lib/pisces-h01-local")
NAME = re.compile("[a-z][a-z0-9-]{0,30}")
MAX_BYTES = 64 * 1024 * 1024
MAX_FILES = 8192
MAX_CHECKPOINTS = 16
WAKE_CHECKPOINTS = 48


def message(s):
    require(isinstance(s, str) and 1 <= len(s.encode()) <= 4096 and s.strip() and s == s.rstrip("\n")
            and all(c.isprintable() or c == "\n" for c in s), "message_text")
    return public_data(s)


def _path(slot, create):
    if os.geteuid():
        # Only the offline command is available to non-root users. Require
        # an absolute path in a private test directory, not an IDENTITY_DIR.
        p = Path(slot)
        require(p.is_absolute() and p == p.resolve(), "absolute_slot")
        private(p.parent, True)
    else:
        require(NAME.fullmatch(slot), "slot_name")
        if create and not ROOT.exists():
            ROOT.mkdir(mode=0o700)
        require(ROOT == ROOT.resolve(strict=True), "state_location")
        private(ROOT, True)
        p = ROOT / slot
    require(p == p.resolve(), "state_location")
    return p


def layout(slot):
    p = _path(slot, False)
    private(p, True)
    guard = fields(parse(private(p/"guard").read_bytes(), 2048), ("profile", "instance", "version"))
    require(guard["version"] == ALGORITHM and re.fullmatch("[0-9a-f]{32}", guard["instance"]),
            "scope_mismatch")
    path = p/"checkpoints"
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and not st.st_mode & 0o077 and st.st_uid ==
            (os.geteuid() or 65534), "checkpoint_location")
    return p, guard


@contextmanager
def locked(slot, profile, create=False, *, continuity=False):
    """The operator owns the lock and bound provider. No product identity can be imported."""
    p = _path(slot, create)
    if create:
        require(not p.exists(), "new_location_required")
        p.mkdir(mode=0o700)
        (p/"checkpoints").mkdir(mode=0o700)
        if os.geteuid() == 0:
            os.chown(p/"checkpoints", 65534, 65534)
        write_private(p/"guard", canonical(dict(profile=profile, version=ALGORITHM,
                                                 instance=secrets.token_hex(16))).encode())
    p, info = layout(slot)
    require(profile is None or info["profile"] == profile, "provider_mismatch")
    with private(p/"guard").open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Fault("writer_busy") from exc
        # A v2 handover protects v1 callers too. The existing guard remains byte-identical.
        if not continuity:
            require(not os.path.lexists(p/"continuity.owner"),"continuity_handover")
        yield p, info


def generation(data, limit=MAX_CHECKPOINTS):
    entries = {p.name for p in data.iterdir()}
    require(len(entries) <= limit and
            entries == {f"v{i}" for i in range(1, len(entries)+1)}, "incomplete_checkpoint")
    return len(entries)


def _copy(source, dest, *, personal=False, wide=False):
    """Only during isolated import or export. No shell, archive extraction or payload symlinks."""
    from .archive_policy import IMAGE_FILES,IMAGE_BYTES
    require(type(wide) is bool and (not wide or personal is True),"private_slot_only")
    file_limit,size_limit=(IMAGE_FILES,IMAGE_BYTES) if wide else (MAX_FILES,MAX_BYTES)
    total = files = 0
    identity = "pisces" if personal else "testfish"

    def walk(rel):
        nonlocal total, files
        for p in (source/rel).iterdir():
            files += 1
            r = rel/p.name
            require(files <= file_limit and len(r.parts) <= 48, "checkpoint_files")
            new = dest/r
            st = p.lstat()
            if stat.S_ISDIR(st.st_mode):
                new.mkdir(mode=0o700)
                if str(r) in ("tmp", "requests", "private/view", f"ids/{identity}/run/logs"):
                    continue
                walk(r)
            elif stat.S_ISLNK(st.st_mode):
                # Native identity new installs precisely these two classes
                # of links. Never follow, evaluate or rebase a user link.
                target = p.readlink()
                require((str(r) == "ids/default" and str(target) == identity) or
                        (str(r.parent) in (f"ids/{identity}/skills", f"ids/{identity}/kernel")
                         and target == Path("/repo/skills")/p.name
                         and target.is_dir() and target.resolve() == target), "checkpoint_link")
                new.symlink_to(target)
            else:
                require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "checkpoint_type")
                # Reservation markers describe consumed FDs in an already dead
                # process. New workers have distinct per-launch FD capabilities.
                if r.parent == Path("private") and re.fullmatch(r"slot\.[0-9]+", p.name):
                    require(st.st_size == 0, "transport_marker")
                    continue
                total += st.st_size
                require(total <= size_limit, "checkpoint_size")
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as inp:
                    require(os.fstat(fd) == st, "checkpoint_changed")
                    data = inp.read(st.st_size+1)
                require(len(data) == st.st_size, "checkpoint_changed")
                write_private(new, data)
                if st.st_mode & 0o100:
                    new.chmod(0o700)
    walk(Path("."))
    return files, total


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def classic_limit(base):
    """Classic path only. The global default and unextended slots keep their old limit."""
    from . import archive_policy
    if not os.path.lexists(base/archive_policy.POLICY):
        return WAKE_CHECKPOINTS
    guard=parse(private(base/"guard").read_bytes(),2048)
    return archive_policy.limit(base,guard)


def _capacity(personal, extended):
    if extended:
        from .archive_policy import EXTENDED
        require(personal and extended is True,"private_slot_only")
        return EXTENDED
    return WAKE_CHECKPOINTS if personal else MAX_CHECKPOINTS


def restore(home, data, creating, *, personal=False, extended=False, wide=False):
    require(type(wide) is bool and (not wide or extended and not creating),"private_slot_only")
    require(os.geteuid() and not any(home.iterdir()), "scratch_required")
    limit = _capacity(personal,extended)
    seq = generation(data, limit)
    require((seq == 0) == creating and seq < limit, "checkpoint_required")
    if creating:
        n = Native(home, personal=personal)
        if personal:
            (n.id/"library").mkdir(mode=0o700)
        c = Control.create(home/"private", n.id, n.root, dict(h01_enabled=True))
        (n.work/c.cfg["probe_dir"]).mkdir(mode=0o700)
    else:
        _copy(private(data/f"v{seq}", True), home, personal=personal,wide=wide)
        c = Control(home/"private")
        require(c.identity.name == ("pisces" if personal else "testfish"), "identity_role")
        n = Native(home, resume=True, personal=personal)
        require(budget.snapshot(c.directory)["paused"] and not (n.run/"dispatcher.token").exists()
                and not (n.run/"step_pids").exists(), "not_stopped")
        # A previous cap stays paused. The next grant is operator-only and
        # is stored separately so replay cannot restore or spend a budget.
        prior = c.directory / f"closed-{seq}.sqlite"
        require(not prior.exists(), "duplicate_cap")
        (c.directory/budget.FILENAME).rename(prior)
    require(n.id == c.identity and n.root == c.root and c.cfg["h01_enabled"]
            and not c.cfg["external_delivery_enabled"] and c.cfg["identity_scope"] == "single_user",
            "identity")
    # File offsets and inodes change on restore. Rebuild the projection
    # solely from the preserved native log. No previous DB is copied.
    with session(c) as r:
        r.drain()
        require(state_digest(r.db) == replay(c)["digest"] and not describe(r.db)["faults"],
                "projection")
    return n.root


def save(home, data, *, personal=False, extended=False, wide=False):
    require(type(wide) is bool and (not wide or extended),"private_slot_only")
    require(os.geteuid(), "nonroot_checkpoint")
    limit = _capacity(personal,extended)
    seq = generation(data, limit)
    c = Control(home/"private")
    require(c.identity.name == ("pisces" if personal else "testfish"), "identity_role")
    require(budget.snapshot(c.directory)["paused"] and
            not (c.identity/"run/dispatcher.token").exists() and
            not (c.identity/"run/step_pids").exists() and seq < limit, "not_stopped")
    # The controller and every worker namespace have already exited.
    pending = data/("writing-"+secrets.token_hex(10))
    pending.mkdir(mode=0o700)
    _copy(home, pending, personal=personal,wide=wide)
    sync_dir(pending)
    pending.rename(data/f"v{seq+1}")
    sync_dir(data)


def result(obj, pin, checks, *, exchange=None):
    """Validate anonymized control receipts and the operator's own requested local reply."""
    fields(obj, ("root", "incoming", "reply", "reply_text", "decision", "model", "calls",
                 "prior_steps", "steps", "presentations", "shell_exits", "usage", "stopped",
                 "paused", "drained", "ledger_matches", "replay_matches", "sent_external",
                 "incoming_hash", "request_hashes"),("slack",) if exchange else ())
    if exchange:
        exchange.expect(obj)
    uid(obj["root"])
    uid(obj["incoming"])
    if obj["decision"] == "replied":
        uid(obj["reply"])
        message(obj["reply_text"])
    else:
        require(obj["decision"] == "no-reply" and obj["reply"] is obj["reply_text"] is None,
                "chat_boundary")
    require(all(obj[k] is True for k in ("stopped", "paused", "drained", "ledger_matches",
                                         "replay_matches")) and (exchange is not None or obj["sent_external"] is False),
            "trial_incomplete")
    require(obj["model"] == pin and obj["request_hashes"] == [x["sha256"] for x in checks] and
            number(obj["calls"], 1, 6, integer=True) == len(checks)
            and obj["usage"] == {k:sum(i["usage"][k] for i in checks) for k in ("in_tok", "out_tok")},
            "usage_mismatch")
    require(number(obj["steps"], 1, integer=True) > number(obj["prior_steps"], integer=True)
            and re.fullmatch("[0-9a-f]{64}", obj["incoming_hash"]), "continuity")
    number(obj["presentations"], 1, 6, integer=True)
    require(type(obj["shell_exits"]) is list and 1 <= len(obj["shell_exits"]) <= 6, "execution")
    for code in obj["shell_exits"]:
        number(code, 0, 0, integer=True)
    return obj


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
