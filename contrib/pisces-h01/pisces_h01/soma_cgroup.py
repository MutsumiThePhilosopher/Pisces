"""Read scoped memory and CPU data from the sampler's visible Linux cgroup v2 mount."""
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
CPU_STAT = {
    "cgroup_cpu_usage": "usage_usec",
    "cgroup_cpu_throttled_periods": "nr_throttled",
}
CPU_QUOTA = "cgroup_cpu_visible_quota"
CPU_CEILING = "cpu_visible_ceiling"
CPU_METRICS = {name: "linux.cgroup2.cpu.stat." + field for name, field in CPU_STAT.items()}
CPU_METRICS[CPU_QUOTA] = "linux.cgroup2.visible.cpu.max"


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


def memory_values(mount, leaf, hierarchy_root):
    used = current(leaf)
    ceiling, headroom = visible_bounds(mount, leaf, hierarchy_root, used)
    return dict(zip(METRICS, (used, ceiling, headroom), strict=True))


def cpu_quota(mount, leaf, hierarchy_root):
    """Smallest finite quota/period ratio encountered in the visible hierarchy."""
    limit = None
    for path in (leaf, *leaf.parents):
        try:
            quota, period = read(path / "cpu.max", 64).split()
        except FileNotFoundError:
            # The global root can lack a CPU bandwidth controller.
            return limit if path == mount and hierarchy_root else None
        except (OSError, ValueError):
            return None
        if not period.isdigit() or len(period) > 20 or int(period) == 0:
            return None
        if quota != b"max":
            if not quota.isdigit() or len(quota) > 20 or int(quota) == 0:
                return None
            normalized = 1000 * int(quota) // int(period)
            limit = normalized if limit is None else min(limit, normalized)
        if path == mount:
            break
    return limit


def cpu_values(mount, leaf, hierarchy_root):
    stats = {}
    try:
        for line in read(leaf / "cpu.stat", 4096).splitlines():
            key, _, value = line.partition(b" ")
            if key and key not in stats and value.isdigit() and len(value) <= 20:
                stats[key] = int(value)
            else:
                stats[key] = None
    except (OSError, ValueError):
        pass
    return {**{name: stats.get(field.encode()) for name, field in CPU_STAT.items()},
            CPU_QUOTA: cpu_quota(mount, leaf, hierarchy_root)}


def scoped_readings(*groups):
    values = {}
    try:
        membership = read(SELF_CGROUP, 65536)
        where = location(membership, read(SELF_MOUNTINFO, 2**20))
        if where is not None:
            for _, measure in groups:
                values.update(measure(*where))
            if membership != read(SELF_CGROUP, 65536):
                values.clear()
    except (OSError, ValueError):
        values.clear()
    return {name: dict(value=values[name], sensor=sensor) if values.get(name) is not None else {"error": "unknown"}
            for metrics, _ in groups for name, sensor in metrics.items()}


def memory_readings():
    return scoped_readings((METRICS, memory_values))


def resource_readings():
    return scoped_readings((METRICS, memory_values), (CPU_METRICS, cpu_values))
