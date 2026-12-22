"""Same-owner round cadence, including one verified interrupted handoff."""

import os
from dataclasses import fields, replace

from pisces_h01 import limits
from pisces_h01.codec import hashed, require
from pisces_h01.continuity.policy import (
    OWL, PUBLIC_POLICY, TERRA_HOLD, UNLIMITED, Grant, PublicGrant,
)

from . import period_resume as resume
from . import period_read_resume as public_read
from . import period_tail as tail

SCHEMA = "pisces.paired.until/17"
ALLOW = "same-budget-after-drain-zero-round-rest"
READ = "same-budget-after-drain-public-https-unlimited"
READ_PARENT = "0c7870eb6e12b6e750c15ba16dad049e3eccdd27098d7582df91944392cb4cf8"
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
            or obj.get("allow") == READ
            and type(obj.get("generation")) is int
            and obj["generation"] >= 71
            and obj.get("reading") is not None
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
    if not window(obj, started):
        return False
    if obj["allow"] == READ:
        origin = explicit(parent) and parent["allow"] == tail.ALLOW and hashed(parent) == READ_PARENT
    elif obj["allow"] == tail.ALLOW:
        origin = explicit(parent) and parent["allow"] == ALLOW and hashed(parent) == tail.PARENT
    else:
        origin = resume.explicit(parent) and hashed(parent) == PARENT
    return (
        origin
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


def public(terms):
    return (explicit(terms) and terms["allow"] == READ) or resume.public_hold(terms) or public_read.explicit(terms)


def authorize(terms, grant):
    """Run after epoch binding. An installed operator floor always wins."""
    reading = public(terms)
    require(not (resume.public_hold(terms) or public_read.explicit(terms)) or type(grant) is PublicGrant, "public_handoff")
    require(type(grant) is not PublicGrant or reading, "public_handoff")
    if not explicit(terms) and grant.rest_ms:
        return grant
    require(
        (explicit(terms) or resume.explicit(terms) or public_read.explicit(terms))
        and not os.path.lexists(limits.PATH)
        and grant.rest_ms in (0, 300_000)
        and grant.managed_image
        and grant.initiative_limit == UNLIMITED
        and grant.terra_spent >= TERRA_HOLD,
        "round_cadence",
    )
    current = replace(grant, rest_ms=0)
    if reading and type(current) is Grant:
        require(not current.web_reads, "public_handoff")
        attrs = {f.name: getattr(current, f.name) for f in fields(Grant)}
        current = PublicGrant(**dict(attrs, web_reads=UNLIMITED, public_policy=PUBLIC_POLICY))
    match(terms, current)
    return current


def match(terms, grant):
    """The same authority must bind every block, including historical blocks."""
    enabled = public(terms)
    require((type(grant) is PublicGrant) == enabled and
            grant.web_reads == (UNLIMITED if enabled else 0), "public_handoff")
