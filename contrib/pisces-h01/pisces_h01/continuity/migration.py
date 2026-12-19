"""Explicit two-phase transfer of a single reasoning lease, never a new persona.

The target's read test is an ordinary charged compute unit with no ability
to execute. Only portable data is transferable. New observations continue
to enter the original inbox during the operation.
"""
from __future__ import annotations

import asyncio
from ..codec import (Fault, Rejected, canonical, fields, flag, hashed, name, one, parse, require,
                     uid)
from .context import Invocation
from .journal import change, uuid4
from .sessions import session_key
from .threads import Threads

PROMPT="""Private session transfer check only. Read the attached focus. Do not run tools,
reply to another person or use a Bash fence. Return a JSON object without commentary.
Copy thread, work_ref and waiting from focus. Add open, hypotheses, discarded, evidence,
page from focus.workset.material and receipts from focus.workset. Missing arrays are [].
If page is absent, use null. If focus.workset has only page, use that page and empty
arrays. Preserve exact values, order and ambiguities. This check cannot authorize any action."""


def expected(focus):
    w=focus["workset"]
    material=w.get("material",{})
    return dict(thread=focus["thread"],work_ref=focus["work_ref"],waiting=focus["waiting"],
                **{k:material.get(k,[]) for k in ("open","hypotheses","discarded","evidence")},
                page=material.get("page",w.get("page")),receipts=w.get("receipts",[]))


def unsettled(j,tid):
    return [a for a,row in j.items("action").items() if row.data.get("thread")==tid and
            row.data["state"] not in ("finished","failed","rejected","cancelled")]


def abort(j,tid,reason):
    old=j.get("migration",tid,required=True)
    if old.data["state"]!="prepared":
        return False
    j.emit("migration.aborted",[change("migration",tid,old,dict(old.data,
           state="aborted",reason=name(reason),ended=j.clock()))],[old.ref],dict(thread=tid))
    return True


def recover(j):
    for tid,old in j.items("migration").items():
        if old.data["state"]=="prepared" and old.data["target"]["epoch"]!=j.epoch:
            abort(j,tid,"ownership_loss")


class Transfer:
    def __init__(self,gateway):
        self.g=gateway
        self.j=gateway.j

    def inspect(self,tid):
        """Report eligibility and affinity. No background provider selection."""
        t,w=Threads(self.j).get(tid)
        current=self.j.get("session",session_key(tid,"monolith"))
        report=self.g.ledger.report()
        labels=set(t.domains+w.domains)
        for _,x in self.g.inbox.relevant(tid):
            labels.update(x.domains)
        scores={}
        for backend,b in self.g.grant.backends.items():
            reason=None
            status=report["providers"][backend]
            try:
                self.g.sessions.check(backend,"monolith",labels)
                choices=self.g.grant.choices(backend,"monolith")
                require(report["remaining"] and status["left"],"no_quota")
                held=b.price(b.max_input,choices["receive"])
                if b.cost_cap is not None:
                    require(status["committed"]+held<=b.cost_cap,"cost_reservation")
                require(not report["pending"],"request_pending")
                require(not unsettled(self.j,tid),"action_pending")
                require(t.data["state"]=="runnable","thread_waiting")
            except Rejected as exc:
                reason=str(exc)
            rows=[r.data for r in self.g.ledger.current().values() if r.data["provider"]==backend]
            samples=[x["elapsed_ms"] for x in rows if "elapsed_ms" in x]
            scores[backend]=dict(eligible=reason is None,reason=reason,model=b.model,
                affinity=bool(current and current.data["provider"]==backend),units=len(rows),
                failures=sum(x["state"] in ("failed","rejected","unknown") for x in rows),
                expected_ms=sum(samples)//len(samples) if samples else None,
                work_bytes=len(canonical(w.data).encode()),budget=status)
        return scores

    def prepare(self,tid,target,native_system,*,abbreviated=False):
        g,j=self.g,self.j
        require(g.cfg.worksets and (not flag(abbreviated) or g.grant.purpose=="synthetic"),
                "worksets_required")
        require(not g.admitting and not g.active and not g.queue,"gateway_busy")
        with j._mutex:
            t,w=Threads(j).get(tid)
            current=j.get("session",session_key(tid,"monolith"),required=True)
            prior=j.get("migration",tid)
            require(not prior or prior.data["state"]!="prepared","migration_frozen")
            require(current.data["status"] in ("warm","cold") and current.data["epoch"]==j.epoch
                    and not (current.data.get("checkpoint") or {}).get("waiting"),"session_not_ready")
            state=self.inspect(tid)
            one(target,state,"backend_disabled")
            require(state[target]["eligible"],state[target]["reason"] or "target_refused")
            view=Threads(j).portable(tid,abbreviated=abbreviated)
            b=g.grant.backends[target]
            b.allows(view["domains"],"monolith")
            probe=Invocation("monolith",tid,uuid4(),dict(system=native_system,max_output=b.max_output,
                                messages=[dict(role="user",content=PROMPT)]),depends=tuple(w.data["versions"]))
            binding=g.sessions.new(tid,"monolith",target,current.data["generation"]+1,
                                   policy=g.sessions.policy(target,probe))
            binding["rollover"]="migration"
            received=j.get("cursor","inbox")
            plan=dict(schema="pisces.migration/1",state="prepared",thread=tid,revision=t.version,
                epoch=j.epoch,grant=g.grant.id,source=current.data["id"],previous=current.ref,
                target=binding,watermark=j.cursor,inbox=received.data["watermark"] if received else 0,
                work_ref=w.ref,work_hash=hashed(view),domains=view["domains"],at=j.clock(),
                challenge=hashed(expected(view)),dependencies=g.inbox.deps.snapshot(w.data["versions"]),
                probe=probe.segment,intent=hashed(probe.native),abbreviated=abbreviated)
            j.emit("migration.prepared",[change("migration",tid,prior,plan)],[t.ref,w.ref,current.ref],
                   dict(thread=tid,source=current.data["provider"],target=target,
                        policy="explicit",affinity=state[target]["affinity"]))
            return probe

    def commit(self,probe,result,checkpoint):
        g,j=self.g,self.j
        tid=probe.thread
        with j._mutex:
            old=j.get("migration",tid,required=True)
            plan=old.data
            session=j.get("session",session_key(tid,"monolith"),required=True)
            unit=j.get("unit",result.id,required=True)
            u=unit.data
            target=plan["target"]
            g.controls.check("monolith",u["fence"])
            require(plan["state"]=="prepared" and plan["probe"]==probe.segment and
                    plan["epoch"]==j.epoch and plan["grant"]==j.grant and session.ref==plan["previous"]
                    and session.data["id"]==plan["source"] and g.sessions.staged(u)
                    and u["state"]=="completed" and u["manifest"]["read_test"]
                    and u["receipt"]==result.receipt.wire() and not result.receipt.tools,"invalid_probe")
            require(not g.ledger.pending() and not unsettled(j,tid),"pending_effect")
            require(g.inbox.deps.valid(plan["dependencies"]),"dependencies_changed")
            for _,r in g.inbox.relevant(tid):
                g.grant.backends[target["provider"]].allows(r.domains,"monolith")
                require(r.data["ordinal"]<=plan["inbox"],"correction_in_flight")
            view=Threads(j).portable(tid,abbreviated=plan["abbreviated"])
            require(hashed(view)==plan["work_hash"] and hashed(parse(result.receipt.response,65536))
                    ==plan["challenge"],"continuity_loss")
            cold=checkpoint is None
            next_session=dict(target,status="cold" if cold else "warm",synced=u["seq"],
                              abbreviated=plan["abbreviated"],
                              revision=u["revision"],checkpoint=checkpoint)
            note=dict(plan,state="committed",ended=j.clock(),request=result.id,proof=plan["challenge"])
            j.emit("migration.committed",[
                change("session",session_key(tid,"monolith"),session,next_session),
                change("migration",tid,old,note)],[old.ref,session.ref,unit.ref,plan["work_ref"]],
                dict(thread=tid,target=target["provider"],generation=target["generation"]))
            return session.data

    async def move(self,tid,target,system,*,abbreviated=False):
        """Only an operator control surface calls this. No model RPC carries a transfer command."""
        try:
            probe=await asyncio.to_thread(self.prepare,tid,target,system,abbreviated=abbreviated)
        except Rejected as err:
            await asyncio.to_thread(self.j.emit,"migration.degraded",facts=dict(
                thread=uid(tid),reason=name(str(err))))
            raise
        try:
            result=await self.g.submit(probe)
            state=self.j.get("migration",tid).data["target"]
            to=self.g.providers[target]
            snapshot=getattr(to,"checkpoint",lambda _:None)(state["id"])
            old=await asyncio.to_thread(self.commit,probe,result,snapshot)
        except BaseException as exc:
            reason=str(exc) if isinstance(exc,(Rejected,Fault)) else "transfer_failed"
            await asyncio.to_thread(abort,self.j,tid,reason)
            proposed=self.j.get("migration",tid).data["target"]
            retire=getattr(self.g.providers[target],"retire",None)
            if retire:
                await retire(proposed["id"])
            raise
        retire=getattr(self.g.providers[old["provider"]],"retire",None)
        if retire:
            await retire(old["id"])
        return result.id
