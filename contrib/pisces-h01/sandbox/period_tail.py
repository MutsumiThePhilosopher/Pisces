"""One stopped writer, after a metered recap and before the next admission.

Verify a single reviewed journal boundary in addition to the normal feedback
recovery checks. No execution, message transport or credential access here.
"""

import os

from pisces_h01.codec import hashed, require
from pisces_h01.continuity.policy import UNLIMITED

GENERATION = 70
PARENT = "382c51e8395bcc506685eca6c8cb294cbac52ee42edfe14f1d5c5575373d9ffa"
ALLOW = "same-budget-after-verified-recap-tail"
PHASE = "partial_log"
AUTH = "8984decce262a678d7f8338ea9a100aea625ab15e44a2363bb539a03ce6e6e48"
FILES = "2240ab12e987e6e6da9c6d4c7667d5f1c7de788a2ff2386f33306b410163e890"
RECEIPTS = "9cc9cb9b193ec136b4fefff053807ff5d14daae0a6dfbd1fde7aee501e6cd8bb"
BOUNDARY = "9219fe126a08dc1bbf6fd3ef8c60a23fab10ec1b0e0e18d58895cb3660b29093"


def selected(info):
    return (
        info.get("previous") == GENERATION - 1
        and info.get("carry", {}).get("authority") == PARENT
    )


def outer(path, info, authority, g):
    from .managed_period import read

    require(
        selected(info)
        and hashed([info, authority]) == AUTH
        and g.purpose == "private"
        and g.managed_image
        and g.paired_dm
        and not g.web_reads
        and g.rest_ms == 0
        and g.initiative_limit == UNLIMITED,
        "recap_scope",
    )
    names = ("reservation-", "receipt-", "actions-", "mail-attempt-", "mail-receipt-")
    checks = sorted(
        [p.name, hashed(read(p))] for p in path.iterdir() if p.name.startswith(names)
    )
    require(
        hashed(checks) == FILES and not os.path.lexists(path / "actions-086"),
        "recap_outer",
    )


def anchor(generation, view, prefix, tickets, post_hash):
    return hashed(
        {
            "generation": generation,
            "grant": view.grant,
            "owner": PARENT,
            "prefix": prefix,
            "digest": view.checksum(),
            "frontier": view.frontier,
            "rows": [row[:4] for row in tickets],
            "mail": post_hash,
        }
    )


def released(v, stage, body, units, services, actions, confirmed):
    """A released clock with an explicitly revoked recap, never an active reader."""
    last = units[-1]
    service = services[-1]
    clock = v.get("runtime", v.grant, required=True)
    posts = hashed({key: "sent" for key in confirmed})
    tickets = body["tickets"]
    require(
        body["generation"] == GENERATION
        and len(tickets) == len(units) == 86
        and sum(t[4] for t in tickets) == 84
        and len(confirmed) == 2
        and hashed([tickets, confirmed]) == RECEIPTS
        and anchor(GENERATION, v, stage["prefix"], tickets, posts) == BOUNDARY,
        "recap_boundary",
    )
    require(
        clock.ref == v.frontier
        and v.events[v.frontier]["kind"] == "runtime.clock"
        and clock.data["state"] == "released"
        and clock.data["epoch"] == v.epoch
        and clock.data["started"] == clock.data["ended"] == 9
        and not any(
            v.events[k]["kind"] in ("runtime.closed", "runtime.stopped")
            for k in v.order
            if v.events[k]["grant"] == v.grant
        ),
        "recap_release",
    )
    require(
        service["role"] == "monolith"
        and service["state"] == "closed"
        and service["reason"] == "revoked"
        and service["errors"] == [PHASE]
        and service["units"] == [last["request"]]
        and not service["jobs"]
        and service["segment"] == last["segment"]
        and service["thread"] == last["thread"] == clock.data["subject"]
        and last["role"] == "recap"
        and last["provider"] == "codex"
        and last["state"] == "completed"
        and last["accounting"] == "known"
        and not any(a["request"] == last["request"] for a in actions),
        "recap_terminal",
    )
    return clock.data["started"]


def archived(mark, entries, stamp, frame):
    require(
        mark["prior_phase"] == PHASE
        and mark["boundary"] == BOUNDARY
        and mark["proof"] == RECEIPTS
        and not mark["action"]
        and len(entries) == frame["report"]["used"] == stamp["reserved"] == 86
        and mark["attempted"] == 9
        and stamp["generation"] == GENERATION
        and stamp["prior_phase"] == PHASE
        and frame["mail"]["sent"] == 2,
        "recap_archive",
    )
