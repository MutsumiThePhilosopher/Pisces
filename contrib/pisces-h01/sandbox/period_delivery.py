"""One reviewed handoff after an acknowledged post outlived its worker timer.

The failed seal and already consumed message remain immutable. No commands,
message text, credentials or retry instructions leave the isolated replay.
"""

from pisces_h01.codec import hashed, key, require, uid
from pisces_h01.continuity.journal import digest

from . import period_timeout as timeout

SCHEMA = "pisces.paired.until/13"
PROOF = "pisces.closed-delivery/1"
ALLOW = "one-reviewed-delivery-same-funds"
GENERATION = 65
PARENT = "68566a035c413a51316557f49b5182efc4f8465452d72ecbee7c0e55fae6305b"
ATTEMPT = "c632869729d068aed4d065e1173b123a7bca2564cc27382fa069e34203b50033"
EARLIEST = 1797818213
INBOX = 1797817579
UNTIL = 1797897600


def parent_matches(generation, state, grant, authority, receipt):
    return (
        generation == GENERATION
        and hashed(
            ["reviewed-delivery/1", generation, state, grant, authority, receipt]
        )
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
        and EARLIEST <= started < obj["until"] == UNTIL
    )


def inherited(obj, parent, started):
    from . import period_epoch as epoch

    return (
        window(obj, started)
        and parent["schema"] == timeout.SCHEMA
        and parent["allow"] == timeout.ALLOW
        and parent["generation"] == timeout.GENERATION
        and parent.get("owl") == obj.get("owl") == epoch.OWL
        and parent.get("reading") == obj.get("reading")
        and all(
            obj[k] == parent[k]
            for k in (*epoch.FIXED, "funding", "context", "study", "pair", "until")
        )
        and obj["predecessor_span"] == parent["id"]
        and obj["id"] != parent["id"]
        and obj["initiatives"] == parent["initiatives"] - 1 == 2
        and obj["paid_micro_cny"] == parent["paid_micro_cny"] + 207833 == 9369016
        and obj["terra_spent"] == parent["terra_spent"] == 973315
    )


def inbox_start(started, block):
    require(INBOX <= EARLIEST <= started <= block < UNTIL, "delivery_inbox")
    return timeout.inbox_start(INBOX, block)


def closed_job(s, u, a, last):
    r = u["receipt"]
    return (
        u["role"] == "monolith"
        and u["mode"] == "tools"
        and u["provider"] == "deepseek"
        and u["state"] == "completed"
        and u["accounting"] == "known"
        and u["presented"]
        and not u.get("cancel_at")
        and timeout.tool_turn(r)
        and r["request"] == u["request"] == a["request"]
        and r["epoch"] == u["epoch"] == a["epoch"] == s["owner"]
        and r["grant"] == a["grant"] == u["grant"]
        and u["segment"] == s["segment"]
        and a["thread"] == s["thread"] == u["thread"]
        and a["role"] == "monolith"
        and a["run"] == s["run"]
        and a["fence"] == u["fence"]
        and a["revision"] == u["revision"]
        and a["call"]
        and a["id"] == key("proposal", u["request"], a["call"])
        and a["state"] == "finished"
        and a.get("rc") == 0
        and a.get("result")
        and a["attempts"] == 1
        and 0 < a["started"] <= a["ended"]
        and not any(
            a.get(k)
            for k in (
                "pending",
                "reason",
                "partial",
                "published",
                "refusals",
                "timeout",
                "denial",
            )
        )
        and len(a["effects"]) == int(last)
    )


def review(s, units, actions, parts):
    """Match the complete service, six ordered results and one sent part."""
    if not (
        s["code"] == 1
        and s["errors"] == ["tool_expired"]
        and s["reason"] == "failed"
        and s["state"] == "closed"
        and s["role"] == "monolith"
        and len(units)
        == len(actions)
        == len(set(s["jobs"]))
        == len(set(s["units"]))
        == 6
        and len(parts) == 1
        and s["jobs"] == [x["id"] for x in actions]
        and s["units"] == [u["request"] for u in units]
        and all(
            closed_job(s, u, a, i == 5)
            for i, (u, a) in enumerate(zip(units, actions, strict=True))
        )
    ):
        return False
    a, p = actions[-1], parts[0]
    (effect,) = a["effects"]
    result = {
        "purpose": "share",
        "parts": ["sent"],
        "requested": 1,
        "confirmed": 1,
        "simulation": False,
    }
    group = key("outbound", a["grant"], a["request"], "share")
    if not (
        a["capability"] == "staged_local"
        and a["ended"] - a["started"] > 15000
        and effect["operation"] == "slack"
        and effect["receipt"] == hashed(result)
        and p.get("state") == "sent"
        and p.get("purpose") == "share"
        and not p.get("reason")
        and p["group"] == group
        and p["id"] == key("slack.part", group, 1)
        and p["total"] == p["index"] == 1
        and p.get("notice")
        and p.get("out")
        and all(p[k] == a[k] for k in ("thread", "epoch", "request", "grant"))
        and a["started"]
        <= effect["at"]
        <= p["at"]
        <= p["ended"]
        <= effect["committed"]
        <= a["ended"]
    ):
        return False
    attempt = {
        k: p[k] for k in ("request", "purpose", "index", "out", "grant", "version")
    }
    return hashed(dict(attempt, key=p["id"])) == ATTEMPT


def verify(path, info, frame, seal, proof, rows, mail):
    from . import managed_period as owner

    attempts = list(path.glob("mail-attempt-*"))
    receipts = list(path.glob("mail-receipt-*"))
    require(
        len(attempts) == len(receipts) == 1
        and len(rows) == 6
        and proof["sent"] == mail["share"] == mail["delivered"] == 1
        and not mail["reply"]
        and not mail["answer"]
        and not frame["mail"]["received"]
        and frame["actions"] == seal["executions"] == seal["reserved"] == 6
        and info["carry"]["block"] == 1
        and info["carry"]["inbox_start"] == INBOX
        and frame["summary"]["started"] == 1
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
        and sum(x["charge"] for x in rows) == 207833,
        "delivery_scope",
    )
    attempt = owner.read(attempts[0])
    item = uid(attempt["key"])
    require(
        hashed(attempt) == ATTEMPT
        and attempt["request"] == uid(proof["request"])
        and attempt["grant"] == frame["grant"]
        and attempt["index"] == 1
        and attempt["purpose"] == "share"
        and item
        == key(
            "slack.part", key("outbound", frame["grant"], proof["request"], "share"), 1
        )
        and attempts[0].name == "mail-attempt-" + item
        and receipts[0].name == "mail-receipt-" + item
        and owner.read(receipts[0])
        == {"key": item, "status": "delivered", "grant": frame["grant"]}
        and digest(proof["evidence"]),
        "delivery_receipt",
    )
    return True
