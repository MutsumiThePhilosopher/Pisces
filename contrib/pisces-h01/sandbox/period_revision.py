"""One reviewed handoff after the #66 inbox revision. No prior lease is resumed."""

from pisces_h01.codec import hashed, require, uid
from pisces_h01.continuity.journal import digest

from . import period_delivery as parent_policy
from . import period_pair, period_timeout

SCHEMA = "pisces.paired.until/14"
ALLOW = "one-reviewed-revision-same-funds"
PROOF = "pisces.pending-revision/1"
GENERATION = 66
EARLIEST = 1797821044
RECEIVED_MS = 1797820961307
INBOX = parent_policy.INBOX
UNTIL = parent_policy.UNTIL
PARENT = "4acd84dc7b0a6a26ebac2455a177c5314496a1ae1540b66416812ad98bbd4ec5"
EVIDENCE = "32065606a6df54932c6751ab230734e7aaff496149eb7241f2413f4c7e11364e"
ATTEMPT = "37fbfaf90c3cb898768920966971c7d8b369310687c8788d2b8b10afc2e5d8b2"


def parent_matches(generation, state, grant, authority, receipt):
    return (
        generation == GENERATION
        and hashed(["revision/1", generation, state, grant, authority, receipt])
        == PARENT
    )


def window(obj, started):
    return (
        obj.get("schema") == SCHEMA
        and obj.get("allow") == ALLOW
        and obj.get("generation") == GENERATION
        and "reviewed" in obj
        and "refresh" not in obj
        and "agency" not in obj
        and type(started) is int
        and EARLIEST <= started < RECEIVED_MS // 1000 + 10800
        and obj["until"] == UNTIL
    )


def inbox_start(started, block):
    require(EARLIEST <= started <= block < UNTIL, "revision_inbox")
    return period_timeout.inbox_start(INBOX, block)


def same_scope(obj, parent):
    from . import period_epoch as epoch

    return (
        parent["schema"] == parent_policy.SCHEMA
        and parent["allow"] == parent_policy.ALLOW
        and parent["generation"] == parent_policy.GENERATION
        and parent["material"] == period_pair.DISPLAY
        and obj["material"] == period_pair.ORIGINAL
        and obj.get("owl") == parent.get("owl") == epoch.OWL
        and obj.get("reading") == parent.get("reading")
        and all(
            obj[k] == parent[k]
            for k in (*epoch.FIXED, "funding", "context", "study", "pair", "until")
            if k != "material"
        )
    )


def inherited(obj, parent, started):
    return (
        window(obj, started)
        and same_scope(obj, parent)
        and obj["predecessor_span"] == parent["id"] != obj["id"]
        and obj["initiatives"] == parent["initiatives"] - 1 == 1
        and obj["paid_micro_cny"] == parent["paid_micro_cny"] + 1_104_844 == 10_473_860
        and obj["terra_spent"] == parent["terra_spent"] == 973315
    )


def missed(x):
    return (
        x.get("state") == "dropped"
        and x.get("reason") == "grant_ended_before_composition"
        and x.get("lease") is None
        and x.get("version") == 24
        and x.get("received") == RECEIVED_MS
        and not any(
            k in x
            for k in (
                "unit",
                "out",
                "claimed",
                "body_hash",
                "delivery",
                "prior_job",
                "outcome",
            )
        )
        and x.get("ticket", {}).get("instance") == x.get("id")
    )


def review(services, units, actions, parts, replies, proofs):
    """Bind every field in the isolated replay, including order, results and effects."""
    if not (
        len(services) == 2
        and len(units) == len(actions) == len(proofs) == 34
        and len(replies) == len(parts) == 1
        and missed(replies[0])
        and services[-1]["errors"] == ["pending_revision"]
        and parts[0]["state"] == "sent"
        and parts[0]["purpose"] == "share"
        and all(
            a["state"] == "finished"
            and a.get("rc") == 0
            and a.get("result")
            and not a.get("pending")
            and not a.get("partial")
            for a in actions
        )
        and all(
            u["accounting"] == "known"
            and u["provider"] == "deepseek"
            and (
                period_timeout.earlier_empty(u, services, actions)
                if i == 13
                else u["state"] == "completed"
            )
            for i, u in enumerate(units, 1)
        )
    ):
        return False
    return hashed([services, units, actions, parts, replies, proofs]) == EVIDENCE


def verify(path, info, frame, seal, proof, rows, mail):
    from . import managed_period as owner

    attempts = list(path.glob("mail-attempt-*"))
    receipts = list(path.glob("mail-receipt-*"))
    require(
        len(attempts) == len(receipts) == 1
        and proof["evidence"] == EVIDENCE
        and uid(proof["incoming"])
        and digest(proof["ticket"])
        and proof["sent"]
        == mail["share"]
        == mail["delivered"]
        == frame["mail"]["received"]
        == 1
        and not mail["reply"]
        and not mail["answer"]
        and len(rows)
        == frame["actions"]
        == seal["executions"]
        == seal["reserved"]
        == 34
        and info["carry"]["block"] == 1
        and info["carry"]["inbox_start"] == INBOX
        and frame["summary"]["started"] == 2
        and parent_matches(
            seal["generation"],
            seal["digest"],
            frame["grant"],
            info["carry"]["authority"],
            proof["receipt"],
        )
        and all(
            not x["withdrawn"]
            and x["provider"] == "deepseek"
            and x["sample"]["role"] == "monolith"
            and 0 <= x["charge"] <= x["held"]
            for x in rows
        )
        and sum(x["charge"] for x in rows) == 1_104_844,
        "revision_scope",
    )
    attempt = owner.read(attempts[0])
    item = uid(attempt["key"])
    require(
        hashed(attempt) == ATTEMPT
        and attempt["grant"] == frame["grant"]
        and attempt["request"] == rows[6]["id"]
        and attempt["purpose"] == "share"
        and attempts[0].name == "mail-attempt-" + item
        and receipts[0].name == "mail-receipt-" + item
        and owner.read(receipts[0])
        == {"key": item, "status": "delivered", "grant": frame["grant"]},
        "revision_receipt",
    )
    return True
