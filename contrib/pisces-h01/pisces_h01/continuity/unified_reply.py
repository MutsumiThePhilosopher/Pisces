"""Opt-in synthetic route through the scheduler and the sealed local exchange only."""
from __future__ import annotations

import asyncio

from sandbox import slack_api, slack_gate, slack_native, slack_pair
from ..codec import Fault, Rejected, hashed, key, require
from ..runtime import session
from .communication import CONVERSATION
from .context import Invocation
from .first_reply import claim, identify, prepare, slot as inner_slot
from .journal import change
from .outbound import revoke
from .native import Launch
from .outer_reply_proof import begin_attempt, finish_attempt, reserve, slot


def scope(dm):
    require(dm.real is False and dm.link is None and dm.host.outer is None
            and type(dm.store) is slack_pair.Store and dm.store.rpc is not slack_api.https
            and dm.g.grant.purpose == "synthetic" and dm.g.grant.paired_dm and
            dm.g.cfg.shared_mind and not dm.g.cfg.unified_agency and
            all(getattr(p,"external",True) is False
                                        for p in dm.g.providers.values()), "unified_scope")


async def run(dm, job):
    scope(dm)
    g, j, host = dm.g, dm.j, dm.host
    ident = job["id"]
    row = j.get("reply", ident, required=True)
    obs = j.get("inbox", job["source"], required=True)
    threads = obs.data["observation"]["threads"]
    # Prefer the routed current work subject; otherwise the durable conversation.
    candidates = [tid for tid in threads if tid != dm.thread] + [dm.thread]
    tid = next((tid for tid in candidates
                if (record := j.get("thread", tid)) and record.data["state"] == "runnable"), None)
    outer_id = slot(j, job["segment"])
    if j.get("cursor", outer_id) or j.get("cursor", inner_slot(j,job["segment"])):
        # A durable prior attempt cannot buy a new model call.
        await dm.transition(ident, ("queued",), "dropped", reason="unified_prior_claim")
        return None
    if not tid or host.launches or not g.controls.room("monolith"):
        # Keep the paired poller and outstanding compute live during contention.
        await asyncio.sleep(.05)
        return None

    def check(unit=None):
        scope(dm)
        dm.allowed()
        g.controls.check("monolith")
        if host.authorize:
            host.authorize(tid, "monolith")
        require(not g.draining and dm.outbound.current(job["version"])
                and row.ref == j.get("reply",ident,required=True).ref,
                "unified_stale")
        if unit is not None:
            require(g.valid(unit), "unified_stale")

    check()
    worker = Launch(host, tid, "monolith", None, (CONVERSATION,), (row.ref,))
    host.launches[worker.segment] = worker
    try:
        inv = Invocation("monolith", tid, worker.segment, dict(
            system="Use the current workset and the paired input. Return a single literal reply.",
            messages=[dict(role="user", content=(
                "If a reply is useful, propose it as exactly "
                "continuity reply <<'MESSAGE', a newline, the reply, a newline, and MESSAGE. "
                "If no reply is useful, use NO_REPLY as the body. "
                "If sandbox_job is available, pass the literal as its single value. "
                "Otherwise use one bash code fence. Do not add commentary or other commands."))],
            max_output=min(4096,g.grant.receive)), (CONVERSATION,), (row.ref,))
        out = await g.submit(inv)
        unit = j.get("unit", out.id, required=True).data
        require(out.usable, "unified_unusable")
        check(unit)
        payload = dict(response=out.receipt.response, tools=out.receipt.tools)
        product = prepare(g, unit, ident, **payload)
        inner = j.get("cursor", identify(g, product))
        if inner:
            await dm.transition(ident, ("queued",), "dropped", reason="unified_prior_claim")
            return None
        proof = claim(g, unit, product)
        if not product.parts:
            # No model interpretation on this path; the standalone decision is bound above.
            await dm.transition(ident, ("queued",), "no_reply", refs=[proof], unit=out.id)
            return "no_reply"
        lease = reserve(g, unit, product, proof, **payload)
        status = "simulated"
        sent = 0
        first = {}
        async with dm.outbound.sending:
            for index, body in enumerate(product.parts, 1):
                try:
                    await dm.outbound.pace(lambda: check(unit))
                except (Rejected, Fault):
                    status = "skipped"
                    break
                attempt = begin_attempt(g, unit, lease, ident, index, body, **payload)
                # The actual operator-side exchange code receives a fixed synthetic
                # envelope; it cannot post to Slack in this mode.
                try:
                    result, evidence = await asyncio.to_thread(_exchange, dm, job, lease, index,
                                                               body, lambda: check(unit))
                except Exception:
                    result, evidence = "unknown", {}
                if index == 1 and result == "simulated":
                    first = {**evidence, "body_hash": lease.digests[0]}
                if index > 1:
                    group = key("outbound", j.grant, unit["request"], "reply")
                    part_id = key("slack.part", group, index)
                    part = dict(id=part_id,group=group,index=index,request=unit["request"],
                                version=lease.version,thread=unit["thread"],purpose="reply",
                                grant=j.grant,epoch=j.epoch,total=len(product.parts),
                                digest=lease.digests[index-1],state=result,**evidence)
                    j.emit("part.terminal",[change("part",part_id,None,part)],
                           [attempt,*evidence.values()],facts=dict(state=result,synthetic_unified=True))
                if result == "simulated":
                    finish_attempt(g, lease, index, attempt, "confirmed")
                    sent += 1
                else:
                    # A returned skip may already have left a reservation. Never re-submit.
                    status = "unknown"
                    break
        if j.get("reply", ident, required=True).ref == row.ref:
            await dm.transition(ident, ("queued",), "simulated" if first else status,
                                unit=out.id, completed_parts=sent, **first,
                                refs=[j.get("cursor", lease.id, required=True).ref,
                                      *[v for k,v in first.items() if k in ("out","notice")]])
        if status == "unknown":
            dm.outbound.blocked = True
            await g.control("force")
        return status
    except Rejected:
        if j.get("reply", ident, required=True).ref == row.ref:
            await dm.transition(ident, ("queued",), "failed", reason="unified_rejected")
        return "failed"
    finally:
        host.launches.pop(worker.segment, None)
        host.wake.set()


def _exchange(dm, job, lease, index, body, check):
    check()
    require(slack_native.verified_body(body) == body,"unified_body")
    with dm.serial, dm.store.locked():
        check()
        ex = slack_gate.Exchange(dm.store, dm.j.instance, check, real=False)
        if index == 1:
            ticket = job["ticket"]
            ex.compose(ticket, dm.writer)
            incoming, anchor = lease.incoming, job["anchor"]
        else:
            group = key("outbound", dm.j.grant, lease.request, "reply")
            ticket = ex.extra(key("slack.part", group, index), dm.writer, initiative=False)
            incoming = None
            with session(dm.c) as r:
                anchor = slack_native.at_root(r, ticket)
        try:
            prior = len(dm.n.rows())
            check()
            if incoming:
                dm.n.call("chat","reply","--reply-to",incoming,ticket["address"],data=body)
            else:
                dm.n.call("chat","send","--to",ticket["address"],data=body)
            row, = [r for r in dm.n.rows()[prior:] if r["type"]=="message"
                    and r.get("from")==dm.n.name]
            require(row["content"]==body,"unified_native_body")
            def submit(packet):
                check()
                require(packet["out"]==row["step_id"] and packet["incoming"]==incoming
                        and hashed(packet["body"])==lease.digests[index-1], "unified_packet")
                return ex.submit(packet)
            result = slack_native.dispatch(dm.n,dm.c,ticket,prior,anchor,incoming,row,early=True,
                                            submit=submit,extra=None if incoming else check,
                                            conversation=True)
            if result == "simulated":
                notice, = [r for r in dm.n.rows("delivery")
                           if r.get("trigger_step")==row["step_id"]]
                return result,dict(out=row["step_id"],notice=notice["step_id"])
            return "unknown",{}
        finally:
            revoke(dm.c,ticket)
