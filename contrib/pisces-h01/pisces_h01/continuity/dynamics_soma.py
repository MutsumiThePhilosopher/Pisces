"""Authenticated native Soma readings for the existing H02 owner."""
from .. import events, soma
from ..codec import Fault, Rejected
from ..runtime import session


def observed(runtime, *, owner=None, laboratory=False):
    """Read the signed latest sample in the caller's existing H01 session."""
    try:
        x = soma.latest(runtime.db)
        if not x:
            return None
        control = runtime.control
        sid = x["id"]
        step = runtime.store.ref(sid)
        try:
            event = events.verify(control, runtime.store.adapter.original(runtime.db, sid))
        except Rejected as exc:
            raise Fault("h02_soma_integrity") from exc
        ts = event["observed_at"]
        if (step["branch"] != control.root or event["branch_id"] != control.root
                or event["mode"] != "actual" or event["producer"] != "observer"
                or event["kind"] != "h01.soma.sampled" or event["event_id"] != sid
                or not 0 <= runtime.now() - ts <= 2 * runtime.cfg["sample_interval_seconds"] * 1000):
            return None
        payload = event["payload"]
        readings = payload["readings"]
        if (payload["simulated"] != bool(x["simulated"])
                or x["simulated"] and not laboratory or readings != x["readings"] or x["ts"] != ts):
            return None
        if owner is not None and readings.get("sample_owner") != dict(
                value=list(owner), sensor="continuity.owner"):
            return None
        return x
    except (Rejected, ValueError, KeyError, TypeError, OverflowError):
        return None


def latest(j, *, owner=None, laboratory=False):
    try:
        with session(j.control, now=j.clock) as runtime:
            return observed(runtime, owner=owner, laboratory=laboratory)
    except (Rejected, ValueError, KeyError, TypeError, OverflowError):
        return None


def latest_disk(j, *, owner=None):
    sample = latest(j, owner=owner)
    if not sample:
        return None, None
    disk = sample["readings"].get("free_bytes", {})
    free = disk.get("value")
    floor = j.control.cfg["disk_floor_bytes"]
    if disk.get("sensor") != "statvfs" or type(free) is not int or free < 0 or type(floor) is not int or floor <= 0:
        return sample["id"], None
    return sample["id"], max(0., 1. - free / (4. * floor))
