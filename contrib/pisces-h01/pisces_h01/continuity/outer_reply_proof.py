"""Offline outer mail contract. Never imports a transport or executes a proposal."""
from dataclasses import dataclass

from ..codec import fields, hashed, key, require
from .communication import CONVERSATION, NEXT, parse_product
from .feedback import live
from .journal import change


@dataclass(frozen=True)
class Lease:
    id: str
    request: str
    observed: str
    incoming: str
    grant: str
    epoch: int
    version: int
    call: str | None
    digests: tuple
    result: str


def _inspect(g, e, reply_id, *, response, tools):
    # Intentionally reconstruct from journal and raw result, not first_reply.prepare.
    j = g.j
    require(g.grant.purpose == "synthetic" and g.grant.paired_dm
            and g.cfg.shared_mind and not g.cfg.unified_agency
            and e["role"] == "monolith" and g.valid(e),
            "outer_offline_scope")
    row = j.get("reply", reply_id, required=True)
    t = row.data
    obs = j.get("inbox", t["source"], required=True)
    unit = j.get("unit", e["request"], required=True)
    receipt, manifest = unit.data["receipt"], unit.data["manifest"]
    version = e["readset"].get(CONVERSATION)
    require(unit.data["state"] == "completed" and unit.data["accounting"] == "known"
            and unit.data.get("presented") and receipt.get("remote_end")
            and receipt.get("harness_end") and receipt["result_hash"] == hashed([response, tools]),
            "outer_receipt")
    observation = obs.data["observation"]
    require(t["state"] == "queued" and t["grant"] == j.grant
            and t["epoch"] == j.epoch and live(j, t) and version is not None
            and t["version"] == version and g.inbox.deps.valid({CONVERSATION: version})
            and observation["source"] == "paired.dm" and t["incoming"] in observation["refs"]
            and e["thread"] in observation["threads"] and t["source"] in manifest["shown"]
            and any(x["kind"] == "delta" and x["id"] == t["source"]
                    and obs.ref in x["refs"] for x in manifest["included"])
            and set(row.domains + obs.domains) <= set(manifest["domains"]), "outer_ticket")
    call = None
    if e["provider"] == "deepseek":
        require(e["mode"] == "tools" and response is None and len(tools) == 1, "outer_literal")
        item = fields(tools[0], ("id", "name", "value"))
        call = item["id"]
        require(item["name"] == "sandbox_job", "outer_literal")
        code = item["value"]
    else:
        require(e["provider"] == "codex" and not tools and type(response) is str, "outer_literal")
        framing = response.removesuffix("\n").split("\n")
        require(framing[0] == "```bash" and framing[-1] == "```", "outer_literal")
        code = "\n".join(framing[1:-1])
    require(type(code) is str and len(code.encode()) <= 12900, "outer_literal")
    lines = code.removesuffix("\n").split("\n")
    require(lines[0] == "continuity reply <<'MESSAGE'" and lines[-1] == "MESSAGE"
            and "MESSAGE" not in lines[1:-1], "outer_literal")
    body = "\n".join(lines[1:-1])
    parts, _ = parse_product(body, g.grant.reply_parts, reply=True)
    require(body == ("\n" + NEXT + "\n").join(parts) if parts else body == "NO_REPLY",
            "outer_literal")
    return row, obs, unit, version, call, parts


def reserve(g, e, product, inner_ref, *, response=None, tools=()):
    """Bind only an independently parsed, already-proved Monolith product."""
    j = g.j
    with j._mutex:
        row, obs, unit, version, call, parts = _inspect(
            g, e, product.reply, response=response, tools=tools)
        inner_id = key("first-reply-h03-experiment", j.control.root, j.instance, row.data["segment"])
        inner = j.get("cursor", inner_id, required=True)
        result = unit.data["receipt"]["result_hash"]
        require(bool(parts) and inner.ref == inner_ref and inner.data == dict(
                    request=e["request"], reply=product.reply, source=row.data["source"],
                    version=version, grant=e["grant"], epoch=e["epoch"],
                    provider=e["provider"], digest=hashed(parts), result=result, state="proof_only")
                and (product.request, product.reply_ref, product.observation_ref, product.source,
                     product.segment, product.version, product.provider, product.call, product.parts,
                     product.digest, product.result_hash)
                == (e["request"], row.ref, obs.ref, row.data["source"], row.data["segment"],
                    version, e["provider"], call, parts, hashed(parts), result), "outer_mismatch")
        # Does not include an epoch or request: ambiguity survives reauthorization/restart.
        ident = slot(j, row.data["segment"])
        require(not j.get("cursor", ident), "outer_already_reserved")
        lease = Lease(ident, e["request"], obs.ref, row.data["incoming"], e["grant"], e["epoch"],
                      version, call, tuple(map(hashed, parts)), result)
        payload = {**vars(lease), "digests": list(lease.digests), "states": ["reserved"] * len(parts)}
        j.emit("workspace.consumed", [change("cursor", ident, None, payload)],
               [inner.ref, unit.ref, row.ref, obs.ref], facts={"synthetic_outer_only": True})
        return lease


def slot(j, segment):
    return key("synthetic-outer-first", j.control.root, j.instance, segment)


def begin_attempt(g, e, lease, reply_id, index, body, *, response=None, tools=()):
    """Persist an uncertain attempt before a synthetic exchange can be submitted."""
    j = g.j
    with j._mutex:
        row, obs, unit, version, call, parts = _inspect(
            g, e, reply_id, response=response, tools=tools)
        ident = slot(j, row.data["segment"])
        current = j.get("cursor", ident, required=True)
        bind = Lease(ident, e["request"], obs.ref, row.data["incoming"], e["grant"], e["epoch"],
                     version, call, tuple(map(hashed, parts)), unit.data["receipt"]["result_hash"])
        require(lease == bind and all(
                    current.data.get(k) == (list(v) if k == "digests" else v)
                    for k, v in vars(bind).items()), "outer_wrong_lease")
        states = list(current.data["states"])
        require(type(index) is int and 1 <= index <= len(states)
                and type(body) is str and hashed(body) == lease.digests[index - 1], "outer_changed_part")
        require(all(x == "confirmed" for x in states[:index - 1]), "outer_unconfirmed_prior")
        require(states[index - 1] == "reserved", "outer_already_attempted")
        states[index - 1] = "unknown"
        return j.emit("workspace.consumed", [change("cursor", ident, current,
                      {**current.data, "states": states})], [current.ref, obs.ref, unit.ref],
                      facts={"synthetic_outer_only": True, "part": index, "outcome": "unknown"})


def finish_attempt(g, lease, index, attempt, outcome):
    j = g.j
    require(g.grant.purpose == "synthetic" and outcome in ("confirmed", "not_submitted"),
            "outer_simulation")
    with j._mutex:
        row = j.get("cursor", lease.id, required=True)
        states = list(row.data["states"])
        require(row.ref == attempt and row.data["grant"] == lease.grant == j.grant
                and row.data["epoch"] == lease.epoch == j.epoch
                and 1 <= index <= len(states) and states[index-1] == "unknown"
                and j.detail(attempt)["facts"].get("part") == index, "outer_unbound_receipt")
        states[index-1] = outcome
        return j.emit("workspace.consumed", [change("cursor", lease.id, row,
                      {**row.data, "states": states})], [row.ref, lease.observed],
                      facts={"synthetic_outer_only": True, "part": index, "outcome": outcome})


def simulate(g, e, lease, reply_id, index, body, outcome, *, response=None, tools=()):
    """Fault-cut fixture; no transport callback."""
    require(outcome in ("unknown", "confirmed", "not_submitted"), "outer_simulation")
    attempt = begin_attempt(g, e, lease, reply_id, index, body, response=response, tools=tools)
    if outcome != "unknown":
        finish_attempt(g, lease, index, attempt, outcome)
    return outcome
