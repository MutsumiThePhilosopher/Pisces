"""Estimate one work file's storage footprint without entering its authority path."""
from hashlib import sha256
import os

from ..adapter import plain_file
from ..codec import Fault, hashed
from .stage import FILE_SIZE, verified_publication


def estimate(stage, changes):
    if len(changes) != 1:
        return None
    plan, = changes
    if plan.key.parts[0] != "workdir" or plan.after == "directory":
        return None
    dest = stage.c.identity / plan.key
    parent = dest.parent
    prior_blocks = None
    try:
        if parent.resolve(strict=True) != parent:
            return None
        with plain_file(stage.root / plan.key) as staged:
            size = os.fstat(staged.fileno()).st_size
        if plan.before is not None:
            # The stage read set already checked this path's contents. Take an
            # allocation sample without pinning the old inode during replace.
            with plain_file(dest) as prior:
                info = os.fstat(prior.fileno())
                if info.st_dev != parent.stat().st_dev:
                    return None
                prior_blocks = info.st_blocks
        volume = os.statvfs(parent)
        block = volume.f_frsize
        if size < 0 or size > FILE_SIZE or block <= 0 or volume.f_bavail < 0:
            return None
    except (OSError, Fault, ValueError):
        return None
    available = volume.f_bavail * block
    allocated = ((size + block - 1) // block) * block
    minimum = available - allocated
    forecast = dict(confidence="estimated", publication=hashed([plan.receipt()]), payload_bytes=size,
                    block_bytes=block, estimated_allocation=allocated, free_before=available,
                    estimated_free_after=minimum)
    if prior_blocks is not None:
        # The new file is prepared while the old file still occupies storage.
        # Other open handles can keep the old blocks allocated after replace.
        prior_allocation = prior_blocks * 512
        forecast.update(replacement_prior_allocation=prior_allocation,
                        estimated_free_after_with_reclaim=minimum + prior_allocation)
    return forecast


def measure(stage, plan, forecast, intent_ref):
    dest = stage.c.identity / plan.key
    size = forecast["payload_bytes"]
    try:
        if not 0 <= size <= FILE_SIZE or dest.parent.resolve(strict=True) != dest.parent:
            return None
        with plain_file(dest) as published:
            before = os.fstat(published.fileno())
            if before.st_size != size:
                return None
            digest = sha256()
            remaining = size + 1
            # Read at most one extra byte to detect growth, using a bounded buffer.
            while remaining:
                block = published.read(min(remaining, 64 * 1024))
                if not block:
                    break
                digest.update(block)
                remaining -= len(block)
            after = os.fstat(published.fileno())
            volume = os.fstatvfs(published.fileno())
        if (remaining != 1 or digest.hexdigest() != plan.after
                or (before.st_size, before.st_blocks, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_blocks, after.st_mtime_ns, after.st_ctime_ns)
                or volume.f_frsize != forecast["block_bytes"] or volume.f_bavail < 0):
            return None
    except (OSError, Fault, ValueError):
        return None
    available = volume.f_bavail * volume.f_frsize
    lower = forecast["estimated_free_after"]
    upper = forecast.get("estimated_free_after_with_reclaim", lower)
    residual = max(lower - available, 0) + min(upper - available, 0)
    return dict(intent_ref=intent_ref, allocated_bytes=after.st_blocks*512, free_after=available,
                free_space_residual=residual,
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
