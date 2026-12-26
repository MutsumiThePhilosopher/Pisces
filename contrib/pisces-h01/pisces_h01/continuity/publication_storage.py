"""Estimate one new work file before publication, without entering its authority path."""
import os

from ..adapter import plain_file
from ..codec import Rejected, hashed
from .stage import FILE_SIZE, stamp, verified_publication


def estimate(stage, changes):
    if len(changes) != 1:
        return None
    plan, = changes
    if plan.key.parts[0] != "workdir" or plan.before is not None or plan.after == "directory":
        return None
    parent = (stage.c.identity / plan.key).parent
    try:
        if parent.resolve(strict=True) != parent:
            return None
        with plain_file(stage.root / plan.key) as staged:
            size = os.fstat(staged.fileno()).st_size
        volume = os.statvfs(parent)
        block = volume.f_frsize
        if size < 0 or size > FILE_SIZE or block <= 0 or volume.f_bavail < 0:
            return None
    except (OSError, Rejected, ValueError):
        return None
    available = volume.f_bavail * block
    allocated = ((size + block - 1) // block) * block
    return dict(confidence="estimated", publication=hashed([plan.receipt()]), payload_bytes=size,
                block_bytes=block, estimated_allocation=allocated, free_before=available,
                estimated_free_after=available-allocated)


def measure(stage, plan, forecast, intent_ref):
    dest = stage.c.identity / plan.key
    try:
        if dest.parent.resolve(strict=True) != dest.parent:
            return None
        with plain_file(dest) as published:
            before = os.fstat(published.fileno())
            raw = published.read(forecast["payload_bytes"] + 1)
            after = os.fstat(published.fileno())
            volume = os.fstatvfs(published.fileno())
        if (len(raw) != forecast["payload_bytes"] or stamp(raw) != plan.after
                or (before.st_size, before.st_blocks, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_blocks, after.st_mtime_ns, after.st_ctime_ns)
                or volume.f_frsize != forecast["block_bytes"] or volume.f_bavail < 0):
            return None
    except (OSError, Rejected, ValueError):
        return None
    available = volume.f_bavail * volume.f_frsize
    return dict(intent_ref=intent_ref, allocated_bytes=after.st_blocks*512, free_after=available,
                free_space_residual=forecast["estimated_free_after"]-available,
                volume_residual_attribution="unattributed")


def comparison(journal, row):
    """Project quantities only when a same-owner signed intent preceded this receipt."""
    a = row.data
    forecast, measurement = a.get("storage_forecast"), a.get("storage_measurement")
    if type(forecast) is not dict or type(measurement) is not dict or not verified_publication(a):
        return None
    ref = measurement.get("intent_ref")
    if not isinstance(ref, str):
        return None
    intent = journal.events.get(ref)
    terminal = journal.events[row.ref]
    if (not intent or intent["kind"] != "action.running" or intent["seq"] >= terminal["seq"]
            or any(intent[key] != terminal[key] for key in ("epoch", "grant", "boot", "domains"))
            or forecast.get("publication") != hashed(a["published"])):
        return None
    for change in journal.detail(ref)["changes"]:
        if change["collection"] != "action" or change["id"] != a["id"]:
            continue
        old = change["data"]
        pending = old.get("pending") or {}
        if (old.get("storage_forecast") == forecast and pending.get("operation") == "publish"
                and pending.get("intent") == forecast["publication"]):
            return dict(forecast=forecast, observation=measurement)
    return None
