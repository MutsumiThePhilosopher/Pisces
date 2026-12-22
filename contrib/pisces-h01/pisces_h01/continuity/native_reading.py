"""Receipt adapter for OWL motivation. Compares covered inputs, never prose.

The signed terminal action owns the read. A service joins its jobs, native
launch and individual submitted units. Only a later successful service of
the same subject covering the same targets can teach a comparison. Distinct
public content is observation change, not a judgment of useful work.
"""

from __future__ import annotations

from ..codec import hashed
from .journal import parents

UNKNOWN = ("unknown", ())


def current(j, ref, allowed):
    # Only immutable local service receipts are retained in native history.
    event = j.events.get(ref)
    return bool(
        event
        and event["kind"] == "focus.yielded"
        and set(event["domains"]) <= set(allowed)
    )


def previous(j, tid):
    state = j.get("queue", tid)
    if (
        state
        and state.data.get("finish") == "local_final"
        and state.data.get("through")
    ):
        return j.get("service", state.data["through"])
    return None


def acquired(j, service, allowed):
    if not service or not current(j, service.ref, allowed):
        return None
    d = service.data
    event = j.events[service.ref]
    if not (
        d.get("state") == "closed"
        and d.get("role") == "monolith"
        and d.get("segment")
        and d.get("owner") == event["epoch"]
        and d.get("reason") == "local_final"
        and d.get("code") == 0
        and d.get("errors") == []
        and d.get("run")
        and d.get("units")
        and 0 < len(d.get("jobs", [])) <= 64
    ):
        return None
    for ref in parents(event, j.detail(service.ref)):
        start = j.events.get(ref)
        if (
            not start
            or start["kind"] != "focus.acquired"
            or not set(start["domains"]) <= set(allowed)
        ):
            continue
        if (start["epoch"], start["grant"]) != (event["epoch"], event["grant"]):
            continue
        details = j.detail(ref)
        for change in details["changes"]:
            c = change["data"]
            if (
                change["collection"] == "service"
                and change["id"] == d["segment"]
                and c["state"] == "active"
                and c["owner"] == d["owner"]
                and c["role"] == d["role"]
                and c["thread"] == d["thread"]
            ):
                return ref
    return None


def observation(j, service, allowed, start):
    """All comparable items must have a source and an actual value digest."""
    d = service.data
    end = j.events[service.ref]
    items = {}
    for job in d["jobs"]:
        a = j.get("action", job)
        if not a or not set(a.domains) <= set(allowed):
            return None
        fields = a.data
        event = j.events[a.ref]
        if not (
            event["kind"] == "action.terminal"
            and fields.get("state") == "finished"
            and fields.get("rc") == 0
            and not fields.get("pending")
            and not fields.get("partial")
            and fields.get("result")
            and fields.get("request") in d["units"]
            and (event["epoch"], event["grant"]) == (end["epoch"], end["grant"])
            and j.events[start]["seq"] < event["seq"] < end["seq"]
            and all(fields.get(k) == d[k] for k in ("thread", "role", "run"))
        ):
            return None
        unit = j.get("unit", fields["request"])
        if not (
            unit
            and set(unit.domains) <= set(allowed)
            and unit.data.get("state") == "completed"
            and unit.data.get("segment") == d["segment"]
            and unit.data["thread"] == d["thread"]
            and unit.data["role"] == "monolith"
            and (unit.data["epoch"], unit.data["grant"]) == (end["epoch"], end["grant"])
            and unit.data["revision"] == fields["revision"]
            and not unit.data["manifest"].get("read_test")
        ):
            return None
        for effect in fields.get("effects", ()):
            if effect["operation"] != "web":
                continue
            read = effect.get("read")
            if not (
                read
                and "failure" not in read
                and read["ref"] in parents(event, j.detail(a.ref))
                and effect.get("receipt")
                and read.get("value")
                and effect.get("intent")
            ):
                return None
            target = effect["intent"]
            if items.setdefault(target, read["value"]) != read["value"]:
                return None
        activity = fields.get("activity") or {}
        if activity.get("kind") == "shelf_pages":
            # The signed shelf verifier compares exact bytes to the immutable
            # draft. A changing offer number cannot count as new material.
            draft = activity.get("draft")
            if not draft:
                return None
            for page in activity.get("pages", ()):
                items[hashed(["page", draft, page])] = hashed([draft, page])
            for begin, stop, digest in activity.get("ranges", ()):
                items[hashed(["range", draft, begin, stop])] = digest
        if len(items) > 32:
            return None
    return items or None


def compare(j, before, after, allowed, *, activation=None):
    if not before or not after or before.data.get("thread") != after.data.get("thread"):
        return UNKNOWN
    first, second = acquired(j, before, allowed), acquired(j, after, allowed)
    if (
        not first
        or not second
        or j.events[before.ref]["seq"] >= j.events[second]["seq"]
    ):
        return UNKNOWN
    if activation:
        active = j.events[activation.ref]
        start = j.events[second]
        if not (
            active["kind"] == "thread.resumed"
            and (active["grant"], active["epoch"]) == (start["grant"], start["epoch"])
            and before.ref in parents(active, j.detail(activation.ref))
            and activation.ref in parents(start, j.detail(second))
            and j.events[before.ref]["seq"] < active["seq"] < start["seq"]
        ):
            return UNKNOWN
    old = observation(j, before, allowed, first)
    new = observation(j, after, allowed, second)
    if not old or not new or old.keys() != new.keys():
        return UNKNOWN
    return ("unchanged" if old == new else "useful"), (before.ref, after.ref)


def verified_pair(gate, row, active, marker, service, allowed):
    j = gate.j
    if not (
        row
        and active
        and row.data.get("active") == active
        and row.data.get("activation") == marker
        and marker.get("through") == j.events[row.ref]["seq"]
        and marker.get("before_service")
        and active["thread"] == service.data.get("thread")
        and marker.get("grant") == j.grant
        and marker.get("epoch") == j.epoch
    ):
        return UNKNOWN
    before = j.get("service", marker["before_service"])
    return compare(j, before, service, allowed, activation=row)
