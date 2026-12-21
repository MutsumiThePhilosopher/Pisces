"""Same-owner round cadence, including one verified interrupted handoff."""

import os
from dataclasses import replace

from pisces_h01 import limits
from pisces_h01.codec import hashed, require
from pisces_h01.continuity.policy import OWL, TERRA_HOLD, UNLIMITED

from . import period_resume as resume
from . import period_tail as tail

SCHEMA = "pisces.paired.until/17"
ALLOW = "same-budget-after-drain-zero-round-rest"
PARENT = "fca923c10fb34786ec810da3652ccfca46f2a5caa71e5f9f385e3e28366e9515"
EARLIEST = 1797843774
UNTIL = resume.UNTIL
INBOX = resume.INBOX
inbox_start = resume.inbox_start


def explicit(obj):
    return (
        obj.get("schema") == SCHEMA
        and (
            obj.get("allow") == ALLOW
            or obj.get("allow") == tail.ALLOW
            and obj.get("generation") == tail.GENERATION
        )
        and type(obj.get("generation")) is int
        and obj["generation"] > resume.GENERATION
        and obj.get("initiatives") == UNLIMITED
        and not {"reviewed", "refresh", "agency"}.intersection(obj)
    )


def window(obj, started):
    return (
        explicit(obj)
        and type(started) is int
        and EARLIEST <= started < obj["until"] == UNTIL
    )


def inherited(obj, parent, started):
    from .period_epoch import FIXED

    return (
        window(obj, started)
        and (
            explicit(parent)
            and parent["allow"] == ALLOW
            and hashed(parent) == tail.PARENT
            if obj["allow"] == tail.ALLOW
            else resume.explicit(parent) and hashed(parent) == PARENT
        )
        and obj["predecessor_span"] == parent["id"] != obj["id"]
        and parent["generation"] < obj["generation"]
        and obj.get("owl") == parent.get("owl") == OWL
        and obj.get("reading") == parent.get("reading")
        and obj["terra_spent"] >= parent["terra_spent"] >= TERRA_HOLD
        and obj["paid_micro_cny"] >= parent["paid_micro_cny"]
        and all(
            obj[k] == parent[k]
            for k in (*FIXED, "funding", "context", "study", "pair", "until")
        )
    )


def authorize(terms, grant):
    """Run after epoch binding. An installed operator floor always wins."""
    if not explicit(terms) and grant.rest_ms:
        return grant
    require(
        (explicit(terms) or resume.explicit(terms))
        and not os.path.lexists(limits.PATH)
        and grant.rest_ms in (0, 300_000)
        and grant.managed_image
        and grant.initiative_limit == UNLIMITED
        and grant.terra_spent >= TERRA_HOLD,
        "round_cadence",
    )
    return replace(grant, rest_ms=0)
