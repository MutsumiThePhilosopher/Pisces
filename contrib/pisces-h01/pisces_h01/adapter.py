"""The only H01 write path is stock traj append on stdin. Reads follow native file order."""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import time
from pathlib import Path

from .codec import Fault, Rejected, canonical, native_time, parse, require, uid

REPO = Path(__file__).resolve().parents[3]
TRAJ = REPO / "bin/traj"
LINE_MAX = 16 * 1024 * 1024
# Native traj serializes writers, but a reader can see a line between
# write(2) calls. Retry only an incomplete read, never a publication.
TAIL_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16)


def _traj(directory, root, *args, data=b"", binary=TRAJ):
    # No provider settings or inherited SHELLM_RUN_STEP_ID for trusted records.
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8",
           "TRAJ_DIR": str(directory), "TRAJ_ID": uid(root)}
    try:
        p = subprocess.run([binary, *args], input=data, capture_output=True, env=env,
                           cwd=directory, timeout=10, check=False)
        if p.returncode:
            raise Fault("traj_failed")
        return p.stdout.decode().strip()
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        raise Fault("traj_unavailable") from None


def append(directory, root, record, *, binary=TRAJ):
    raw = canonical(record).encode()
    # The trusted appender still validates the typed proposal. Headlong
    # accepts the record on stdin and seals one line below the replay cap.
    large = record.get("source")=="monolith" and record.get("type") in ("thought","action","observation")
    require(len(raw)<(LINE_MAX//2 if large else 144*1024), "event_size")
    result = _traj(directory, root, "append", data=raw, binary=binary)
    if result != uid(record["step_id"]):
        raise Fault("append_id")
    return result


def plain_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        os.close(fd)
        raise Fault("unsafe_trajectory")
    return os.fdopen(fd, "rb")


def line(file):
    start = file.tell()
    data = file.readline(LINE_MAX + 1)
    if not data:
        return None
    if len(data) <= LINE_MAX and not data.endswith(b"\n"):
        parts = [data]
        left = LINE_MAX + 1 - len(data)
        for delay in TAIL_DELAYS:
            time.sleep(delay)
            chunk = file.readline(left)
            parts.append(chunk)
            left -= len(chunk)
            if not left or chunk.endswith(b"\n"):
                break
        data = b"".join(parts)
    if len(data) > LINE_MAX or not data.endswith(b"\n"):
        raise Fault("partial_or_oversized_log")
    try:
        row = parse(data, LINE_MAX)
        require(type(row) is dict and type(row.get("type")) is str
                and 0 < len(row["type"]) <= 128 and type(row.get("step_id")) is str
                and 0 < len(row["step_id"]) <= 128, "malformed_step")
        native_time(row.get("ts"))
    except Rejected:
        raise Fault("malformed_log") from None
    return row, start, file.tell(), hashlib.sha256(data).hexdigest()


def find_log(directory, root):
    """Only direct native trajectory directories under an authorized parent."""
    if directory.resolve(strict=True) != directory:
        raise Fault("unsafe_parent")
    matches = list(directory.glob(uid(root)[:8] + "-*/trajectory.jsonl"))
    if len(matches) != 1:
        raise Fault("missing_or_ambiguous_trajectory")
    path = matches[0]
    if path.resolve(strict=True) != path:
        raise Fault("trajectory_symlink")
    with plain_file(path) as f:
        first = line(f)
    if not first or first[0]["step_id"] != root or first[0]["type"] != "trajectory":
        raise Fault("trajectory_header")
    return path, first[0]


def check_tail(file):
    """Read a single byte at a measured boundary, not the growing suffix."""
    fd = file.fileno()
    for delay in (0, *TAIL_DELAYS):
        if delay:
            time.sleep(delay)
        end = os.fstat(fd).st_size
        if not end:
            raise Fault("empty_log")
        if os.pread(fd, 1, end - 1) == b"\n" and os.fstat(fd).st_size == end:
            return
    raise Fault("partial_log")


class Adapter:
    def __init__(self, control):
        self.control = control
        self.path, header = find_log(control.trajectories, control.root)
        require("parent_traj" not in header, "not_root")

    def publish(self, row):
        if not self.control.cfg["h01_enabled"]:
            raise Rejected("disabled")
        # Use the exact native directory. A same-prefix child must never
        # redirect an authorized write to another branch.
        if self.path.resolve(strict=True) != self.path:
            raise Fault("trajectory_symlink")
        with plain_file(self.path) as f:
            check_tail(f)
        result = _traj(self.control.trajectories, self.control.root, "append",
                       str(self.path.relative_to(self.control.trajectories)),
                       data=canonical(row).encode())
        if result != uid(row["step_id"]):
            raise Fault("append_id")
        # The upstream lock covers a complete line, not fsync. Make the
        # authoritative append durable before advancing the projection.
        with plain_file(self.path) as f:
            os.fsync(f.fileno())
        return result

    def child(self, branch, fork):
        path, header = find_log(self.path.parent, branch)
        require(header.get("parent_traj") == self.control.root
                and header.get("parent_step") == fork, "child_parent")
        return path

    def original(self, db, step):
        r = db.execute("SELECT * FROM steps WHERE id=?", (uid(step),)).fetchone()
        require(r is not None, "missing_ref")
        path = self.path
        if r["branch"] != self.control.root:
            b = db.execute("SELECT fork,mode FROM branches WHERE id=?", (r["branch"],)).fetchone()
            require(b and b["mode"] == "actual", "branch")
            path = self.child(r["branch"], b["fork"])
        with plain_file(path) as f:
            f.seek(r["start"])
            item = line(f)
        if not item or item[3] != r["digest"] or item[0]["step_id"] != step:
            raise Fault("source_changed")
        return item[0]
