"""Change just the paired initiative count on a clean, same-budget handoff."""

from pisces_h01.codec import hashed
from pisces_h01.continuity.policy import UNLIMITED

from . import period_revision

SCHEMA = "pisces.paired.until/15"
ALLOW = "one-drained-successor-no-initiative-count"
PARENT = "7c359fbdeee0bb8fa645ff5617cca3b77eaf88e2c41ac4cccbc2531037e82366"
EARLIEST = 1797823531
UNTIL = period_revision.UNTIL
INBOX = period_revision.INBOX
inbox_start = period_revision.inbox_start


def explicit(obj):
    return (
        obj.get("schema") == SCHEMA
        and obj.get("allow") == ALLOW
        and obj.get("initiatives") == UNLIMITED
        and "reviewed" not in obj
        and "refresh" not in obj
        and "agency" not in obj
    )


def window(obj, started):
    return (
        explicit(obj)
        and type(started) is int
        and EARLIEST <= started < obj["until"] == UNTIL
    )


def inherited(obj, parent, started):
    from . import period_epoch as epoch

    return (
        window(obj, started)
        and parent["schema"] == period_revision.SCHEMA
        and hashed(parent) == PARENT
        and obj["predecessor_span"] == parent["id"] != obj["id"]
        and obj["generation"] > parent["generation"]
        and obj.get("owl") == parent.get("owl") == epoch.OWL
        and obj.get("reading") == parent.get("reading")
        and all(
            obj[k] == parent[k]
            for k in (*epoch.FIXED, "funding", "context", "study", "pair", "until")
        )
    )
