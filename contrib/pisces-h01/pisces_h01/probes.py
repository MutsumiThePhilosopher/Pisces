"""Fixed observers. Only the trusted supervisor opens files or measures resources."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import os
import re
import stat

from . import world
from .codec import (Rejected, canonical, fields, name, number, one, parse, public_data,
                    require, text, uid)

METRICS = {"free_bytes", "queue_depth", "running", "calls_used", "calls_remaining",
           "error_count", "budget_remaining_micro", "tokens_used"}
COVERAGE = {"event/v1": "event_or_interval", "file/v1": "confirmed_probe",
            "resource/v1": "measured", "qualitative": "none"}
_PRIVATE = re.compile(r"(?:^|[_.-])(?:env|passwords?|credentials?|secret|token|key|id_rsa|"
                      r"id_ed25519|pem|pfx|p12|ssh|auth|kubeconfig)(?:$|[_.-])", re.I)


def relative(path):
    parts = text(path, 240).split("/")
    require(1 <= len(parts) <= 8 and
            all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", p) and not _PRIVATE.search(p)
                for p in parts), "probe_path")
    return parts


def field_name(field):
    name(field, 64)
    require(not _PRIVATE.search(field), "probe_field")
    return field


def target(t):
    fields(t, ["matcher"], ["object", "topic", "value", "instance", "test", "field",
                            "equals", "op", "threshold", "hypothesis"])
    matcher = one(t["matcher"], COVERAGE, "matcher")
    if matcher == "qualitative":
        fields(t, ["matcher", "hypothesis"])
        text(t["hypothesis"])
    elif matcher == "event/v1":
        fields(t, ["matcher", "object", "topic"], ["value", "instance"])
        name(t["object"])
        name(t["topic"])
        if "value" in t:
            name(t["value"])
        if "instance" in t:
            uid(t["instance"])
    elif matcher == "file/v1":
        fields(t, ["matcher", "object", "test"], ["field", "equals"])
        relative(t["object"])
        test = one(t["test"], ["exists", "sha256", "field"])
        extra = {"exists": [], "sha256": ["equals"], "field": ["field", "equals"]}[test]
        fields(t, ["matcher", "object", "test", *extra])
        if test == "sha256":
            require(re.fullmatch(r"[a-f0-9]{64}", text(t["equals"], 64)), "digest")
        elif test == "field":
            field_name(t["field"])
            scalar(t["equals"])
    else:
        fields(t, ["matcher", "object", "op", "threshold"])
        one(t["object"], METRICS, "resource")
        one(t["op"], ("lt", "le", "gt", "ge", "eq"))
        number(t["threshold"])
    return matcher


def scalar(v):
    require(type(v) in (str, bool, int, float), "scalar")
    return world.arg(public_data(v))


def _open(stack, path, *, parent=None, directory=True):
    flags = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK
    if directory:
        flags |= os.O_DIRECTORY
    fd = os.open(path, flags, dir_fd=parent)
    stack.callback(os.close, fd)
    return fd


def _fingerprint(st):
    return st.st_ino, st.st_dev, st.st_nlink, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _read(control, parts, field):
    with ExitStack() as stack:
        root = _open(stack, control.work)
        parent = _open(stack, control.cfg["probe_dir"], parent=root)
        try:
            for part in parts[:-1]:
                parent = _open(stack, part, parent=parent)
            st = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return dict(exists=False)
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "non_regular")
        require(st.st_size <= control.cfg["max_probe_bytes"], "too_large")
        fd = _open(stack, parts[-1], parent=parent, directory=False)
        require(_fingerprint(os.fstat(fd)) == _fingerprint(st), "changed")
        data = bytearray()
        while len(data) < st.st_size:
            chunk = os.read(fd, min(65536, st.st_size - len(data)))
            require(chunk, "changed")
            data.extend(chunk)
        require(_fingerprint(os.fstat(fd)) == _fingerprint(st)
                and _fingerprint(os.stat(parts[-1], dir_fd=parent, follow_symlinks=False))
                == _fingerprint(st), "changed")
    detail = dict(exists=True, sha256=hashlib.sha256(data).hexdigest())
    if field:
        detail["field"] = field
        try:
            obj = parse(bytes(data), control.cfg["max_probe_bytes"])
            require(type(obj) is dict and field in obj, "missing")
            detail["value"] = scalar(obj[field])
        except Rejected:
            detail["field_status"] = "unavailable"
    return detail


def file(control, path, field=None):
    """No arbitrary path, shell, program, URI, regular expression or JSONPath interpreter."""
    parts = relative(path)
    if field is not None:
        field_name(field)
    try:
        detail = _read(control, parts, field)
        covered = True
    except (OSError, Rejected):
        detail, covered = {"error": "probe_unavailable"}, False
    return dict(matcher="file/v1", object=path, covered=covered, detail=detail)


def classify(t, detail):
    """Binary probes. Unavailable readings do not turn into 'no'."""
    if t["matcher"] == "file/v1":
        test = t["test"]
        if test == "exists":
            yes = detail["exists"]
        elif test == "sha256" and "sha256" in detail:
            yes = detail["sha256"] == t["equals"]
        elif test == "field" and detail.get("field") == t["field"] and "value" in detail:
            yes = canonical(detail["value"]) == canonical(t["equals"])
        else:
            return None
    elif t["matcher"] == "resource/v1":
        x, y = detail["value"], t["threshold"]
        yes = {"lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y, "eq": x == y}[t["op"]]
    else:
        raise Rejected("binary_probe")
    return "yes" if yes else "no"


def resource(control, metric):
    one(metric, METRICS, "resource")
    try:
        if metric == "free_bytes":
            with ExitStack() as stack:
                statv = os.fstatvfs(_open(stack, control.work))
            return dict(value=statv.f_bavail * statv.f_frsize, sensor="statvfs")
        if metric in ("queue_depth", "running"):
            directory = "pending" if metric == "queue_depth" else "step_pids"
            with ExitStack() as stack:
                run = _open(stack, control.identity / "run")
                fd = _open(stack, directory, parent=run, directory=metric == "queue_depth")
                if metric == "queue_depth":
                    with os.scandir(fd) as entries:
                        count = sum(1 for entry in entries if entry.is_file(follow_symlinks=False))
                else:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or st.st_size > 65536 or st.st_nlink != 1:
                        return {"error": "unknown"}
                    count = 0
                    for line in os.read(fd, 65537).splitlines():
                        if not re.fullmatch(rb"[1-9][0-9]{0,8} [A-Za-z0-9_.-]+", line):
                            return {"error": "unknown"}
                        count += os.path.isdir("/proc/%d" % int(line.split()[0]))
            return dict(value=count, sensor="thinkers." + directory)
    except OSError:
        pass
    return {"error": "unknown"}
