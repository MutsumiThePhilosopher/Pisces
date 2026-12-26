"""Read explicit memory scopes from the sampler's visible Linux cgroup v2 mount."""
from pathlib import Path
import os
import re


SELF_CGROUP = Path("/proc/self/cgroup")
SELF_MOUNTINFO = Path("/proc/self/mountinfo")
METRICS = {
    "cgroup_memory_current": "linux.cgroup2.memory.current",
    "cgroup_memory_visible_limit": "linux.cgroup2.visible.memory.max",
    "cgroup_memory_visible_headroom": "linux.cgroup2.visible.memory_headroom",
}


def read(path, cap):
    with path.open("rb") as stream:
        data = stream.read(cap + 1)
    if len(data) > cap:
        raise ValueError("cgroup source exceeds bound")
    return data


def mount_path(raw):
    decoded = re.sub(rb"\\([0-7]{3})", lambda item: bytes([int(item[1], 8)]), raw)
    return Path(os.fsdecode(decoded))


def location(cgroups, mounts):
    members = [Path(os.fsdecode(line[3:])) for line in cgroups.splitlines() if line.startswith(b"0::")]
    if len(members) != 1 or not members[0].is_absolute() or ".." in members[0].parts:
        return None
    member, = members
    candidates = []
    for line in mounts.splitlines():
        before, separator, after = line.partition(b" - ")
        fields = before.split()
        if not separator or not after.startswith(b"cgroup2 ") or len(fields) < 6:
            continue
        root, mount = map(mount_path, fields[3:5])
        if not root.is_absolute() or not mount.is_absolute() or ".." in root.parts or ".." in mount.parts:
            continue
        if member.is_relative_to(root):
            relative = member.relative_to(root)
            if len(relative.parts) <= 64:
                candidates.append((len(root.parts), mount, mount / relative, root == Path("/")))
    if candidates:
        _, mount, leaf, hierarchy_root = min(candidates)
        return mount, leaf, hierarchy_root
    return None


def counter(path, *, unlimited=False):
    raw = read(path, 64).strip()
    if unlimited and raw == b"max":
        return None
    if not raw.isdigit() or len(raw) > 20:
        raise ValueError("invalid cgroup counter")
    return int(raw)


def current(path):
    try:
        return counter(path / "memory.current")
    except (OSError, ValueError):
        return None


def visible_bounds(mount, leaf, hierarchy_root, leaf_current):
    ceilings, spare = [], []
    for path in (leaf, *leaf.parents):
        try:
            bound = counter(path / "memory.max", unlimited=True)
        except FileNotFoundError:
            # The global hierarchy root has no memory.max.
            if path != mount or not hierarchy_root:
                return None, None
            break
        except (OSError, ValueError):
            return None, None
        if bound is not None:
            use = leaf_current if path == leaf else current(path)
            ceilings.append(bound)
            spare.append(max(0, bound - use) if use is not None else None)
        if path == mount:
            break
    headroom = min(spare) if spare and all(item is not None for item in spare) else None
    return min(ceilings, default=None), headroom


def memory_readings():
    used = ceiling = headroom = None
    try:
        membership = read(SELF_CGROUP, 65536)
        where = location(membership, read(SELF_MOUNTINFO, 2**20))
        if where is not None:
            mount, leaf, hierarchy_root = where
            used = current(leaf)
            ceiling, headroom = visible_bounds(mount, leaf, hierarchy_root, used)
            if membership != read(SELF_CGROUP, 65536):
                used = ceiling = headroom = None
    except (OSError, ValueError):
        used = ceiling = headroom = None
    return {name: dict(value=amount, sensor=sensor) if amount is not None else {"error": "unknown"}
            for (name, sensor), amount in zip(METRICS.items(), (used, ceiling, headroom), strict=True)}
