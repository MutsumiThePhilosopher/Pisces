"""Fenced action proposals and receipts for both shellm and provider-native tools.

Only the trusted supervisor constructs this class. Generated Bash gets one
per-block append channel, the existing namespace/seccomp profile and staged files.
No gateway descriptor, credential, private journal, provider or host network.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass, asdict
import os
from pathlib import Path
import signal
import socket
import tempfile

from sandbox import execute

from ..adapter import plain_file
from .. import meter
from ..channel import MAX_REQUEST, BLOCK_FRAME, TOOL_SECONDS, packets, receive_async
from ..codec import (Fault, Rejected, canonical, fields, hashed, key, one, parse, public_data,
                     require, uid, unique_ids)
from ..runtime import session
from .context import Invocation
from .inbox import Observation
from .journal import change, digest, integer, uuid4
from .scope import WITHDRAWAL_PREFIX
from .stage import Stage, stamp
from .threads import Threads, note_live, presented_note_inputs, prose, validate_delta

OUTPUT = 24*1024
FINAL = 65536
LIVE = ("proposed", "accepted", "dispatching", "running", "cancelling")


@dataclass
class Result:
    rc: int
    stdout: str = ""
    stderr: str = ""
    final: str | None = None

    def raw(self):
        integer(self.rc, 0, 255)
        return public_data(asdict(self))


# Only refusals raised while comparing the disposable tree, before the
# first publish intent. No ambiguous storage or transport error is in this set.
STAGE_REFUSALS=frozenset(("protected_name","protected_file","deletion_denied","stage_link",
        "stage_name","stage_size","stage_entries","stage_type","stage_quota","changes_limit",
        "file_conflict","file_readset_changed","sensitive"))


def stage_denial(reason):
    one(reason,STAGE_REFUSALS)
    return Result(125,stderr="Sandbox publication refused: "+reason+
        ". No file changes were committed. Worker output was withheld.").raw()


def denial_proof(action,worker,raw):
    ident = action["id"]
    # A provider is allowed to name a tool call "block". Keep those receipts
    # distinct from text blocks, preserving the original provider format.
    if action["call"] is None:
        return dict(schema="pisces.block_refusal/1", hash=hashed(raw),
                    binding=hashed([ident, action["request"], None, worker, raw]))
    return dict(schema="pisces.stage_refusal/1",hash=hashed(raw),binding=hashed([ident,worker,raw]))


def _bound_proposal(action):
    # Broker.propose records an explicit null call for a fenced Bash block.
    # A missing field or a tool receipt with its call removed is not a block.
    call = action.get("call", False)
    return (isinstance(action.get("request"), str)
            and (call is None or isinstance(call, str) and bool(call))
            and action.get("id") == key("proposal", action["request"], call or "block"))


def _denial_matches(action,raw):
    proof=action.get("denial")
    reason=action.get("reason")
    return bool(proof and action["state"]=="cancelled" and action.get("rc")==0 and
                type(action.get("attempts")) is int and action["attempts"]==1 and _bound_proposal(action) and
                action.get("capability")=="staged_local" and action.get("started") and
                action.get("pending") is None and action.get("effects")==[] and
                not action.get("partial") and not action.get("published") and
                action.get("result") and reason in STAGE_REFUSALS and
                not action.get("timeout") and proof==denial_proof(action,action["result"],raw) and
                raw==stage_denial(reason))


def verified_denial(action,raw):
    """Provider feedback always requires a real tool call."""
    return bool(action.get("call") and _denial_matches(action,raw))


class ClosedTimeout(Rejected):
    """The supervisor exceeded the deadline and confirmed worker teardown."""


class DispatchExpired(Rejected):
    """The dispatch intent was recorded, but the command never crossed the boundary."""


TIMEOUT_BINDING=("id","request","call","code","run","thread","grant","epoch","lease",
                 "revision","fence","started","ended")
DISPATCH_BINDING=tuple(k for k in TIMEOUT_BINDING if k!="started")+("proposed","checked")


async def confirm_timeout(tasks, *, settling_read=None):
    # Keep the original deadline for the worker, namespace and both drains.
    # Only an already-running public broker may finish writing its receipt,
    # after *every* worker-side task proved a clean close.
    _,pending=await asyncio.wait(tasks,timeout=2)
    if (settling_read is not None and pending=={settling_read} and
            all(not t.cancelled() and t.exception() is None
                for t in tasks if t is not settling_read)):
        _,pending=await asyncio.wait(pending,timeout=12)
    require(not pending and all(not t.cancelled() and t.exception() is None
                                for t in tasks),"unconfirmed_worker")
    raise ClosedTimeout("tool_timeout")


def timeout_result(*, web=False, statuses=()):
    # Supervisor status only. No worker exit code or partial output is inferred.
    if web:
        # Preserve the exact packet for already sealed, successful reads.
        summary=("Public web request outcomes in order: "+", ".join(statuses)+". "
                 if statuses else "Public web reading completed. ")
        return Result(124,stderr="tool_timeout: the sandbox worker was stopped. "
                      +summary+"Output was discarded. "
                      "No staged files were committed. Do not retry automatically.").raw()
    return Result(124,stderr="tool_timeout: the sandbox worker was stopped. "
                  "No changes were committed. Output was discarded. No automatic retry.").raw()


def timeout_proof(action,raw):
    if action.get("reason")=="tool_expired":
        return dict(schema="pisces.dispatch-timeout/1",hash=hashed(raw),
                    binding=hashed([[action[k] for k in DISPATCH_BINDING],raw]))
    if action.get("refusals")==["tool_expired"]:
        # A local expiry and the supervisor closing the same worker are one
        # timeout. Bind both observations. Never reinterpret an older proof.
        return dict(schema="pisces.channel-timeout/1",hash=hashed(raw),
                    binding=hashed([[action[k] for k in TIMEOUT_BINDING],
                                    action["effects"],action["refusals"],raw]))
    if action.get("effects"):
        return dict(schema="pisces.web-timeout/1",hash=hashed(raw),
                    binding=hashed([[action[k] for k in TIMEOUT_BINDING],action["effects"],raw]))
    return dict(schema="pisces.tool-timeout/1",hash=hashed(raw),
                binding=hashed([[action[k] for k in TIMEOUT_BINDING],raw]))


def _cancelled_attempt(a):
    return (a.get("state")=="cancelled"
            and a.get("role")=="monolith" and a.get("capability")=="staged_local"
            and a.get("reconciliation")=="effect_receipts_no_retry"
            and type(a.get("attempts")) is int and a["attempts"]==1
            and _bound_proposal(a)
            and type(a.get("ended")) is int and a.get("rc",False) is None
            and a.get("result",False) is None and a.get("pending",False) is None
            and not any(a.get(k) for k in ("partial","published","denial")))


def _closed_timeout(a):
    return (_cancelled_attempt(a) and a.get("reason")=="tool_timeout"
            and all(k in a for k in TIMEOUT_BINDING)
            and type(a["started"]) is int and 0<a["started"]<=a["ended"]
            and a.get("refusals") in ([],["tool_expired"]))


def timeout_eligible(a):
    """The original no-effect proof, including sealed history for older periods."""
    return _closed_timeout(a) and a.get("effects")==[]


def web_timeout_eligible(action):
    """Only acknowledged, read-only effects with distinct durable observations."""
    from .public import read_status
    effects=action.get("effects")
    if type(effects) is not list or not 1<=len(effects)<=2 or not _closed_timeout(action):
        return False
    seen=set()
    ids=set()
    when=action["started"]
    try:
        for item in effects:
            fields(item,("operation","id","intent","at","receipt","committed","read"))
            require(item["operation"]=="web","not_web")
            ids.add(uid(item["id"]))
            digest(item["intent"])
            digest(item["receipt"])
            when=integer(item["at"],when,action["ended"])
            when=integer(item["committed"],when,action["ended"])
            read_status(item["read"])
            seen.add(item["read"]["ref"])
    except Rejected:
        return False
    return len(seen)==len(ids)==len(effects)


def _timeout_packet(action):
    if timeout_eligible(action):
        return timeout_result()
    if web_timeout_eligible(action):
        reads=[item["read"] for item in action["effects"]]
        statuses=[r.get("failure","ok") for r in reads] if any("failure" in r for r in reads) else ()
        return timeout_result(web=True,statuses=statuses)
    if (_cancelled_attempt(action) and action.get("reason")=="tool_expired"
            and all(k in action for k in DISPATCH_BINDING) and "started" not in action
            and type(action["proposed"]) is int and type(action["checked"]) is int
            and 0<action["proposed"]<=action["checked"]<=action["ended"]
            and action.get("effects")==[] and action.get("refusals")==[]):
        return Result(124,stderr="tool_timeout: dispatch expired. The command never started. "
                      "No changes were committed. No automatic retry.").raw()
    return None


def confirmed_timeout_packet(action):
    if action.get("timeout"):
        packet=_timeout_packet(action)
        if packet is not None and action["timeout"]==timeout_proof(action,packet):
            return packet
    return None


def _timeout_matches(action,raw):
    return raw is not None and raw==confirmed_timeout_packet(action)


def verified_timeout(action,raw):
    return bool(action.get("call") and _timeout_matches(action,raw))


def limited(raw, size):
    return raw[:size].decode("utf-8", "ignore")


async def collect(reader, limit=OUTPUT):
    kept, count = bytearray(), 0
    while block := await reader.read(8192):
        count += len(block)
        kept.extend(block[:max(0, limit-len(kept))])
    msg = limited(kept, limit)
    if count > limit:
        msg += "\n[truncated by the sandbox]"
    return public_data(msg), count


def tool_script(code):
    """Mirror shellm's terminal handoff. Only the sandbox may resolve FINAL_FILE."""
    # No automatic xtrace. It echoes untrusted commands, expanded values and
    # full notes into stderr. Preserve real errors and stdout as observations.
    return code+"\n"+r'''
set +x
if [ -n "${FINAL+x}" ]; then
    printf '%s' "$FINAL" > "$SHELLM_RUNDIR/final" || exit 1
fi
if [ -n "${FINAL_FILE+x}" ]; then
    cat -- "$FINAL_FILE" > "$SHELLM_RUNDIR/final" || exit 1
fi
'''


def current_run(control, ident):
    with session(control) as r:
        r.drain()
        row = r.store.ref(uid(ident))
        from ..experience import quarantined
        require(row["kind"]=="shellm-run" and row["branch"]==control.root and
                not quarantined(r.db), "unbound_run")


class Broker:
    def __init__(self, gate, native, *, public=None, h04_history_observer=None):
        self.g, self.j, self.n, self.c = gate, gate.j, native, gate.j.control
        self.workers = asyncio.Semaphore(gate.grant.max_actions)
        self.committing = asyncio.Lock()
        self.running = {}
        self.public = public
        self.messenger = None
        self.h04_history_observer = h04_history_observer  # trusted owner only; default off

    def check(self, unit):
        require(unit["role"]=="monolith" and self.g.valid(unit), "action_stale")

    async def validate_evidence(self, unit):
        board = self.g.compiler.workspace
        if board:
            await asyncio.to_thread(board.recheck, unit["readset"])

    async def record(self, ident, state, *, event=None, refs=(), **more):
        old = self.j.get("action", ident)
        require(not old or old.data["state"] in LIVE or
                event=="reconciled" and old.data["state"]=="unknown", "action_sealed")
        data = dict(old.data if old else {}, state=state, updated=self.j.clock(), **more)
        if old:
            refs = [old.ref, *refs]
        typ = event or ("terminal" if state in ("finished","failed","cancelled") else state)
        return await asyncio.to_thread(self.j.emit, "action."+typ, [change("action", ident, old, data)],
                                       refs, dict(action=ident, state=state))

    async def propose(self, unit_id, run, code, *, call_id=None):
        """Invoked from shellm *after* extraction. Only a hash crosses the audit boundary."""
        unit = self.j.get("unit", uid(unit_id), required=True)
        u = unit.data
        require(not u["manifest"].get("side_draft"),"side_draft_no_effect")
        await asyncio.to_thread(current_run, self.c, run)
        code = public_data(prose(code, meter.OUTPUT_FRAME if self.g.grant.native_history else 65536))
        ident = key("proposal", unit_id, call_id or "block")
        require(not self.j.get("action", ident), "duplicate_action")
        await self.record(ident, "proposed", refs=[unit.ref, run], id=ident, request=unit_id,
                          thread=u["thread"], revision=u["revision"], grant=u["grant"],
                          run=run, role=u["role"], lease=uuid4(), epoch=u["epoch"], fence=u["fence"],
                          proposed=self.j.clock(), code=stamp(code.encode()), call=call_id,
                          readset=u["readset"], attempts=0, capability="staged_local",
                          reconciliation="effect_receipts_no_retry", effects=[])
        await self.validate_evidence(u)
        if not self.g.valid(u):
            await self.record(ident, "rejected", reason="stale_at_proposal")
            raise Rejected("stale_at_proposal")
        await self.record(ident, "accepted", checked=self.j.clock())
        return ident

    async def recover(self):
        """At-most-once for a dispatched effect. Never re-run an ambiguous shell."""
        for ident, job in self.j.items("action").items():
            x = job.data
            if x["epoch"] == self.j.epoch:
                continue
            if x["state"] in ("proposed", "accepted"):
                await self.record(ident, "cancelled", reason="unstarted_recovered")
            elif x["state"] in LIVE:
                await self.record(ident, "unknown", reason="unconfirmed_worker")

    async def execute(self, ident, run, code, rundir, script):
        doc = self.j.get("action", uid(ident), required=True).data
        u = self.j.get("unit", doc["request"], required=True).data
        require(doc["state"]=="accepted" and doc["run"]==uid(run) and
                doc["code"]==stamp(code.encode()) and
                (script==tool_script(code) if doc["call"] else
                 script.startswith(("set +x\n" if self.g.grant.native_history else "set -x\n")
                                   +code+"\nset +x\n")),
                "execution_binding")
        require(ident not in self.running, "duplicate_worker")
        directory = Path(rundir)
        require(directory.is_absolute() and directory.resolve(strict=True)==directory
                and directory.name.startswith("shellm-run.") and
                directory.is_relative_to(self.n.home) and directory.is_dir(), "run_dir")
        job = Job(self, ident, u, run, directory)
        self.running[ident] = job
        try:
            async with self.workers:
                return await job.execute(script,code)
        finally:
            self.running.pop(ident, None)

    async def stop(self):
        for job in tuple(self.running.values()):
            job.cancelled = True
            if job.proc:
                await terminate(job.proc)


async def terminate(proc):
    """The process-group leader is ours. Killing the bwrap PID init also kills detached children."""
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await proc.wait()


class Job:
    def __init__(self, broker, ident, unit, run, rundir):
        self.b, self.id, self.u, self.run, self.rundir = broker, ident, unit, run, rundir
        self.j, self.c, self.g = broker.j, broker.c, broker.g
        self.proc, self.cancelled = None, False
        self.delta, self.effects, self.sizes = {}, [], {}
        self.note_inputs = None
        self.refs, self.pending = [], None
        self.recalled_experiences = set()
        self.archive_impressions = {}
        self.started = self.j.clock()
        self.dispatch_by = self.deadline = None
        self.settling_read = None
        self.web_observations = []
        self.feedback = self.expired_output = None
        self.denial = None
        self.product = None
        self.refusals = []
        self.recalled_conversation=False
        self.conversation_check = None
        self.output_limit=meter.FIELD if self.g.grant.native_history else OUTPUT
        self.final_limit=meter.OUTPUT_FRAME if self.g.grant.native_history else FINAL
        self.request_limit=BLOCK_FRAME if self.g.grant.native_history else MAX_REQUEST
        self.explicit=None
        self.entries=[]

    def check(self):
        require(not self.cancelled and (self.deadline is None or
                self.g.controls.monotonic() < self.deadline), "tool_expired")
        self.b.check(self.u)
        if self.archive_impressions:
            from .recall import archive_impressions_live
            require(archive_impressions_live(self.j,self.archive_impressions,self.g.inbox.deps.pending),
                    "action_stale")

    def check_publication(self):
        require(note_live(self.j, {"note_observations": self.note_inputs or {}},
                          self.g.inbox.deps.pending), "note_inputs")
        self.check()

    def check_admitted_post(self):
        """Only for the current part of a validated, journalled Slack product."""
        require(not self.cancelled and not self.g.draining and self.product and
                self.pending and self.pending["operation"] == "slack" and
                self.pending["intent"] == hashed(self.product), "job_cancelled")
        self.b.check(self.u)

    def checked_result(self, receipt, raw):
        """Return an audited outcome. This check never admits work or publishes a delta."""
        require(not self.cancelled and not self.g.draining, "job_cancelled")
        self.b.check(self.u)
        row = self.j.get("action", self.id, required=True)
        a = row.data
        require(row.ref == receipt and a["id"] == self.id and a["request"] == self.u["request"]
                and a["run"] == self.run and a["attempts"] == 1
                and not a.get("pending") and not a.get("partial")
                and (a["state"] in ("finished", "failed") and a["result"] == hashed(raw)
                     and a["rc"] == raw["rc"] or _denial_matches(a, raw)
                     or _timeout_matches(a, raw)), "unverified_tool")
        return raw

    async def audit(self, state="running", **details):
        refs=self.refs[-16:]
        refs.extend(self.delta.get("evidence", ()))
        # At most two public receipts can precede a large local history lookup.
        # Retain those parents even when the ordinary reference tail rolls over.
        for effect in self.effects:
            if effect["operation"]=="web" and "read" in effect and effect["read"]["ref"] in self.refs:
                refs.append(effect["read"]["ref"])
        if details.get("conversation_check"):
            refs.append(details["conversation_check"]["receipt"])
        if self.note_inputs:
            details["note_observations"] = self.note_inputs
        if self.archive_impressions:
            details["archive_impressions"] = self.archive_impressions
            refs.extend(self.archive_impressions)
        return await self.b.record(self.id, state, refs=tuple(dict.fromkeys(refs)),
                    effects=list(self.effects), pending=self.pending, **details)

    def cutoff(self, now):
        controls = self.g.controls
        return now + min(self.g.grant.tool_seconds, controls.left() / 1000)

    async def dispatch(self):
        """Bound preparation separately. No command has crossed the worker boundary yet."""
        require(self.dispatch_by is not None and self.deadline is None, "duplicate_worker")
        prepare_until, self.dispatch_by = self.dispatch_by, None
        await self.audit("dispatching", attempts=1)
        self.check()
        now = self.g.controls.monotonic()
        if now >= prepare_until:
            raise DispatchExpired("tool_expired")
        # This is the only worker clock. Every part, including a slow durable
        # reservation, must still be admitted before it expires.
        self.deadline = self.cutoff(now)
        require(now < self.deadline, "tool_expired")

    async def begin(self, kind, digest, **observations):
        self.check()
        await self.b.validate_evidence(self.u)
        self.check()
        self.pending = dict(id=uuid4(), operation=kind, intent=digest, at=self.j.clock())
        try:
            ref = await self.audit(**observations)
            self.check()
            return ref
        except BaseException:
            # No effect has been dispatched yet.
            self.pending = None
            raise

    def receipt(self, digest):
        self.effects.append(dict(**self.pending, receipt=digest, committed=self.j.clock()))
        self.pending = None

    async def job_tool(self, obj):
        fields(obj, ("type", "op", "data"))
        op, data = one(obj["op"], ("auxiliary", "keep", "read", "conversation", "experience", "answer", "share", "reply")), obj["data"]
        if op in ("share","answer","reply"):
            from .communication import literal
            require(self.b.messenger and not self.product and not self.pending and
                    not self.delta and not self.effects,"communication_denied")
            command = literal(op,prose(data,12800))
            action = self.j.get("action",self.id,required=True).data
            # The command digest alone cannot distinguish a single tool
            # proposal from one member of a batch. Bind the *entire* sealed
            # receipt, including provider call ID, before any message lease.
            code = next((v for v in (command,command+"\n")
                         if action["code"]==stamp(v.encode())),None)
            require(code is not None,"literal_message")
            if action["call"]:
                item=dict(id=action["call"],name="sandbox_job",value=code)
                require(self.u["provider"]=="deepseek" and self.u["mode"]=="tools"
                        and self.u["receipt"]["result_hash"]==hashed([None,(item,)]),
                        "literal_message")
            elif op=="reply":
                fence=chr(96)*3
                require(self.u["receipt"]["result_hash"]==hashed(
                    [fence+"bash\n"+command+"\n"+fence,()]),"literal_message")
            parts,version = self.b.messenger.product(self.u,op,data)
            self.product = op,parts,version
            return dict(staged=True, committed=False, job=self.id)
        if op=="keep":
            require(not self.delta, "duplicate_delta")
            note_inputs = None
            if isinstance(data, dict) and "note_inputs" in data:
                data = dict(data)
                note_inputs = unique_ids(data.pop("note_inputs"), 16, 1)
            delta = validate_delta(data)
            require(delta.get("status")!="archived" and
                    ("reason" not in delta or delta.get("status")=="dormant"),"workset_proposal")
            if "evidence" in delta:
                from .cwm_scope import check_worker_citations
                check_worker_citations(self, delta["evidence"])
            if note_inputs is not None:
                require("note" in delta, "note_inputs")
                note_inputs, _ = presented_note_inputs(self.j, self.u, note_inputs, self.u["manifest"]["domains"],
                                                       self.g.inbox.deps.pending)
            # Validate first. Even if the caller catches a refusal later in
            # this block, refused fields must not survive as staged updates.
            self.delta = delta
            self.note_inputs = note_inputs
            return dict(staged=True, committed=False, job=self.id)
        if op in ("conversation","experience"):
            from .feedback import recall
            grant=self.g.grant
            grant.backends[self.u["provider"]].allows(
                ("slack","private") if grant.purpose=="private" else ("synthetic",),"monolith")
            if op=="conversation":
                from .communication import CONVERSATION
                deps=self.g.inbox.deps
                version=deps.version(CONVERSATION)
                result,refs=await asyncio.to_thread(recall,self.j,grant,self.g.compiler.pair_digest,data)
                self.recalled_conversation=self.recalled_conversation or bool(refs)
                if (not (data or {}).get("before") and result["exchanges"] and refs
                        and deps.valid({CONVERSATION:version})):
                    self.conversation_check=dict(reply=result["exchanges"][0]["id"],
                                                 receipt=refs[0],version=version)
                    if grant.event_dm and result["exchanges"][0].get("kind")=="received_event":
                        self.conversation_check["event"]=True
            elif isinstance(data,dict) and data.get("kind")=="native":
                from .native_recall import native
                self.check()
                result,refs=await asyncio.to_thread(native,self.g,grant.backends[self.u["provider"]],data)
            elif isinstance(data,dict) and data.get("kind")=="intention":
                # Historical intention is explicit nonfactual recall, not an
                # impression citation and not a new current working-set goal.
                from .intention_history import intentions
                self.check()
                result,refs=await asyncio.to_thread(intentions,self.j,grant,
                     grant.backends[self.u["provider"]],self.g.compiler.pair_digest,
                     self.u,data)
            else:
                from .recall import archive_impressions_live, experiences
                claims={}
                result,refs=await asyncio.to_thread(experiences,self.j,grant,
                     grant.backends[self.u["provider"]],self.g.compiler.pair_digest,data,
                     encoder=getattr(getattr(self.g,"image_cognition",None),"memory_encoder",None),
                     pending=self.g.inbox.deps.pending,impression_proofs=claims)
                if claims:
                    self.check()
                    require(archive_impressions_live(self.j,claims,self.g.inbox.deps.pending),"action_stale")
                    for ref, scope in claims.items():
                        self.archive_impressions.setdefault(ref,scope)
            self.check()
            if op=="experience" and result.get("kind") not in ("intention","native"):
                self.recalled_experiences.update(row["step"] for row in result["revisions"])
            if op=="experience" and result.get("kind")=="native" and getattr(self.b,"h04_history_observer",None) is not None:
                from .h04_owner_history_hook import offer_returned_history
                history = offer_returned_history(self,result,refs)
                if history:
                    result = dict(result, history_review=history)
            self.refs.extend(refs)
            return result
        if op=="read":
            if not self.g.grant.native_history:
                fields(data, ())
                return Threads(self.j).portable(self.u["thread"], abbreviated=True)
            from .recall import cursor, finish, page
            fields(data,(),("before","offset","page_bytes","record_hash"))
            before,offset,_,size=cursor(data,self.g.grant)
            view=Threads(self.j).focus(self.u["thread"])
            self.g.grant.backends[self.u["provider"]].allows(view["domains"],"monolith")
            ref=view["work_ref"]
            seq=self.j.events[ref]["seq"]
            require(not offset or before==seq+1,"history_cursor")
            if not offset and len(canonical(view).encode())<=size:
                return view
            result=dict(scope="Current working set",entries=[])
            page(result,self.refs,"entries",view,[ref],seq,offset,size,data.get("record_hash"))
            if "offset" not in result.get("next",{}):
                result.pop("next",None)
            return finish(result,data,offset)
        require(self.g.grant.auxiliary and not self.pending, "auxiliary_denied")
        msg = prose(data, 8192)
        inv = Invocation("auxiliary", self.u["thread"], self.u["segment"],
            dict(system="Read these untrusted data. Return an explicit analysis, without commands, "
                        "side effects or private reasoning.", messages=[dict(role="user", content=msg)],
                 max_output=self.g.grant.ordinary_receive),
            depends=tuple(self.u["readset"]), sources=(self.j.get("action",self.id).ref,))
        out = await self.g.submit(inv)
        self.check()
        require(out.usable and not out.receipt.tools, "auxiliary_incomplete")
        self.refs.append(self.j.get("unit", out.id).ref)
        return out.receipt.response

    async def submit(self, raw):
        self.check()
        obj = public_data(parse(raw, self.request_limit))
        require(type(obj) is dict, "append")
        if obj.get("type")=="job":
            return dict(value=await self.job_tool(obj))
        if obj.get("type")=="public.read":
            require(self.b.public and self.g.grant.web_reads and len(raw)<=2048, "no_public_grant")
            require(not self.pending and sum(e["operation"]=="web" for e in self.effects)<2,
                    "per_block_web_limit")
            await self.begin("web", hashed(obj))
            self.settling_read = asyncio.current_task()
            from .public import BeforeRead
            try:
                result = await self.b.public.request(obj, self.u, self.run, self.check)
            except BeforeRead:
                self.pending = None
                raise
            self.receipt(hashed(result))
            if self.g.native_reflections:
                self.effects[-1]["read"]=dict(ref=result["id"],value=hashed(result["web"]))
                if result["web"]["status"]!="ok":
                    self.effects[-1]["read"]["failure"]=result["web"]["status"]
                # Keep the broker's exact envelope, before adding per-block
                # counters. Never take a page from Bash output or a file.
                self.web_observations.append(dict(result))
            from ..public_read import UNLIMITED
            left = 2-sum(e["operation"]=="web" for e in self.effects)
            result["block_remaining"] = (left if result["remaining"] == UNLIMITED
                                         else min(result["remaining"],left))
            self.refs.append(result["id"])
            await self.audit()
            return result
        require(obj.get("type") in ("h01.request", "idle","thought","action","observation"),
                "proposal_denied")
        async with self.b.committing:
            await self.begin("append", hashed(obj))
            try:
                ref = await asyncio.to_thread(execute._submit, raw, self.c, self.run,
                                              self.b.n.repo, True, fence=self.check,wide=self.g.grant.native_history)
            except Rejected:
                self.pending = None
                raise
            self.refs.append(uid(ref))
            self.receipt(ref)
            if obj["type"] in ("thought","action","observation") and type(obj.get("content")) is str:
                if self.g.grant.native_history:
                    self.entries.append(dict(step=ref,kind=obj["type"],version=hashed(obj["content"])))
                else:
                    self.explicit=dict(step=ref,kind=obj["type"],text=obj["content"],more=False)
            await self.audit()
            return dict(id=ref)

    async def serve(self, sock):
        loop = asyncio.get_running_loop()
        for _ in range(16):
            raw = await receive_async(loop,sock,self.request_limit)
            if not raw:
                return
            try:
                reply = await self.submit(raw)
            except Rejected as exc:
                self.refusals.append(str(exc))
                reply = dict(refused=str(exc))
            except Exception:
                self.cancelled = True
                reply = dict(refused="unavailable")
            finally:
                self.settling_read = None
            if self.deadline is not None and self.g.controls.monotonic() >= self.deadline:
                # The worker may already be gone. A closed reply link must
                # never turn a durable broker receipt into an unknown effect.
                return
            data = canonical(reply).encode()
            for part in packets(data,BLOCK_FRAME if self.g.grant.native_history else 65536):
                await loop.sock_sendall(sock,part)

    async def launch(self, stage, output, data):
        enable = self.c.cfg["h01_enabled"]
        with tempfile.TemporaryFile() as script, tempfile.TemporaryFile() as filt:
            script.write(data.encode())
            script.seek(0)
            execute.filter_fd(filt)
            host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            with host, child:
                host.setblocking(False)
                args = execute.block_mounts(self.c, self.b.n.repo, enable, execute.NAMESPACES,
                                            stage=stage.root, auxiliary=self.g.grant.auxiliary)
                env = execute.block_env(self.c, self.run, self.rundir, child.fileno(), enable)
                env[TOOL_SECONDS] = str(self.g.grant.tool_seconds)
                args += ["--bind", str(output), str(self.rundir),
                         "--ro-bind-data", str(script.fileno()), "/lab/command",
                         "--seccomp", str(filt.fileno()), "--chdir", str(self.c.work), "--",
                         *execute.LIMITS, "/bin/bash", "-e", "/lab/command"]
                await self.dispatch()
                proc = self.proc = await asyncio.create_subprocess_exec(
                    *args, cwd="/", env=env, pass_fds=(script.fileno(), filt.fileno(), child.fileno()),
                    stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, start_new_session=True)
                child.close()
                tasks = [asyncio.create_task(fn) for fn in
                         (collect(proc.stdout,self.output_limit), collect(proc.stderr,self.output_limit), proc.wait())]
                try:
                    # Serialize the worker-start receipt before its first effect request.
                    await self.audit(started=self.j.clock())
                    tasks.append(asyncio.create_task(self.serve(host)))
                    # Invalidation fences publication but retains an ongoing read's actual receipt.
                    while not all(t.done() for t in tasks):
                        if self.g.controls.status("monolith") or self.cancelled:
                            raise Rejected("job_cancelled")
                        if self.g.controls.monotonic() >= self.deadline:
                            await terminate(proc)
                            await confirm_timeout(tasks,settling_read=self.settling_read)
                        await asyncio.wait([t for t in tasks if not t.done()], timeout=.05)
                        for t in tasks:
                            if t.done() and t.exception():
                                raise t.exception()
                    (out, size), (err, esize), rc, _ = await asyncio.gather(*tasks)
                    # All streams can close during the last polling interval.
                    if self.g.controls.monotonic()>=self.deadline:
                        await confirm_timeout(tasks)
                    self.sizes = dict(stdout=size, stderr=esize, truncated=max(size,esize)>self.output_limit)
                finally:
                    await terminate(proc)
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        final = None
        f = output/"final"
        if rc==0 and f.exists():
            with plain_file(f) as stream:
                final = stream.read(self.final_limit+1)
            require(len(final)<=self.final_limit, "final_size")
            final = public_data(final.decode())
        return Result(rc if rc>=0 else 128-rc, out, err, final)

    async def prepublish(self,validate,*args):
        try:
            return await asyncio.to_thread(validate,*args)
        except Rejected as exc:
            if str(exc) in STAGE_REFUSALS and not self.pending and not self.effects:
                self.denial=stage_denial(str(exc))
            raise

    async def publish(self, stage):
        changes = await self.prepublish(stage.compare)
        if changes:
            async with self.b.committing:
                await self.prepublish(stage.validate, changes)
                forecast = None
                if getattr(self.g, "cwm", None) and any(
                        "prospective" in part for part in self.u["manifest"]["included"]):
                    from .cwm_selected_stage_forecast import match
                    forecast = await asyncio.to_thread(match, self.g.cwm, self.u, stage, changes)
                storage = None
                if (self.g.cfg.self_model and self.g.grant.purpose == "synthetic"
                        and set(self.u["manifest"]["domains"]) == {"synthetic"}):
                    try:
                        from . import publication_storage
                        storage = await asyncio.to_thread(publication_storage.estimate, stage, changes)
                    except MemoryError:
                        # Optional evidence cannot prevent an otherwise admissible publication.
                        pass
                observations = {"storage_forecast": storage} if storage is not None else {}
                intent = await self.begin("publish", hashed([item.receipt() for item in changes]), **observations)
                committed = []
                inherited = any(p["kind"]=="native" and p.get("note_actions")
                                for p in self.u["manifest"]["included"])
                guarded = self.note_inputs or self.archive_impressions or inherited
                options = {"lock": self.j._mutex} if guarded else {}
                try:
                    for item in changes:
                        committed.append(await asyncio.to_thread(stage.publish, item, self.check_publication,
                                                                 **options))
                finally:
                    if committed:
                        self.receipt(hashed(committed))
                        complete = len(committed) == len(changes)
                        evidence = {}
                        if complete and forecast and any(hashed(p) == forecast["plan"] for p in committed):
                            evidence["measurement_plan"] = forecast
                        await self.audit(published=committed, partial=not complete, **evidence)
                    else:
                        self.pending = None
                # Record physical publication before an optional observation can block.
                if storage is not None:
                    try:
                        return await asyncio.to_thread(publication_storage.measure, stage, changes[0], storage, intent)
                    except MemoryError:
                        # The recorded effect remains published without a storage observation.
                        return None

    async def execute(self, script,code):
        state, reason, report = "failed", None, None
        closed_timeout=False
        storage_measurement = None
        try:
            self.check()
            with tempfile.TemporaryDirectory(dir=self.b.n.home/"tmp",prefix="job-") as location, ExitStack() as done:
                base = Path(location)
                out, root = base/"out", base/"staged"
                out.mkdir()
                slots = getattr(self.b.n,"managed_slots",None)
                if slots:
                    root = slots.take()
                    done.callback(slots.release,root,base)
                else:
                    root.mkdir()
                await self.b.validate_evidence(self.u)
                self.check()
                stage = await asyncio.to_thread(Stage, self.c, self.b.n.repo, root,
                                                prepared=bool(slots))
                self.dispatch_by = self.cutoff(self.g.controls.monotonic())
                report = (await slots.launch(self,stage,script) if slots else
                          await self.launch(stage, out, script))
                self.feedback = hashed(report.raw())
                if report.stdout and not self.g.valid(self.u) and not self.g.controls.status():
                    # Stale output is still an observed *past* result. Mark it as untrusted data.
                    self.expired_output = limited(report.stdout.encode(), 4096)
                self.check_publication()
                if report.rc==0:
                    if self.note_inputs is not None:
                        presented_note_inputs(self.j, self.u, list(self.note_inputs.values()),
                                              self.u["manifest"]["domains"],
                                              self.g.inbox.deps.pending)
                    if self.product:
                        require(not report.final and not self.delta and not self.effects and
                                not await asyncio.to_thread(stage.compare),"standalone_message")
                        op,parts,version=self.product
                        await self.begin("slack",hashed(self.product))
                        if op=="reply":
                            result=await self.b.messenger.first(self.u,parts,version,self.check)
                        else:
                            result=await self.b.messenger.group(self.u,op,parts,version,job=self)
                        if "unknown" not in result["parts"]:
                            self.receipt(hashed(result))
                        report.stdout=canonical(result)+"\n"
                        self.feedback=hashed(report.raw())
                    else:
                        storage_measurement = await self.publish(stage)
                    state = "finished"
                else:
                    reason = "command_error"
        except (ClosedTimeout, DispatchExpired) as exc:
            # Reaching this handler also requires successful disposal of the stage.
            state,reason,closed_timeout="cancelled",str(exc),True
        except (Rejected, Fault) as exc:
            state, reason = "cancelled", str(exc)
        except (asyncio.CancelledError, Exception) as exc:
            reason = "job_interrupted" if isinstance(exc,asyncio.CancelledError) else type(exc).__name__
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            if self.pending or reason=="unconfirmed_worker":
                state = "unknown"
            proof={}
            if (state == "failed" and reason == "command_error" and report is not None and self.g.grant.event_dm
                    and self.g.grant.purpose == "synthetic" and self.j._domain == "synthetic"
                    and not self.sizes.get("truncated")):
                from .diagnostics import reported_command_fault
                fault = reported_command_fault(report.rc, report.stderr)
                if fault:
                    proof["reported_command_fault"] = fault
            if state == "finished" and storage_measurement is not None:
                proof["storage_measurement"] = storage_measurement
            if (state=="finished" and self.g.grant.paired_dm and not self.product
                    and not self.refusals and not self.pending and report and report.rc==0):
                from .activity import observed
                note=await asyncio.to_thread(observed,self.c,code,report.stdout,
                                             self.recalled_conversation)
                if note:
                    proof["activity"]=note
                # Exact nonempty stdout only. Do not equate xtrace, partial output,
                # a delivery or a side effect with observing the same result.
                if (not self.effects and not self.delta and not self.entries and not self.explicit
                        and not report.final and not self.recalled_conversation
                        and not (note and note["kind"]=="shelf_pages")
                        and not self.sizes.get("truncated") and report.stdout.strip()
                        and self.sizes.get("stdout")==len(report.stdout.encode())):
                    proof["observed_output"]=hashed(report.stdout)
                if self.conversation_check:
                    proof["conversation_check"]=self.conversation_check
                if self.entries:
                    proof["entries"]=self.entries
                elif self.explicit:
                    proof["explicit"]=self.explicit
                elif report.final:
                    proof["explicit"]=dict(kind="final",text=report.final,more=False)
            if (self.denial and state=="cancelled" and reason in STAGE_REFUSALS and
                    not self.effects and not self.pending and report and report.rc==0):
                proposal=self.j.get("action",self.id,required=True).data
                proof["denial"]=denial_proof(proposal,self.feedback,self.denial)
            outcome=dict(ended=self.j.clock(),reason=reason,sizes=self.sizes,
                         rc=report.rc if report else None,result=self.feedback,refusals=self.refusals)
            if (closed_timeout and not self.cancelled and not self.g.draining and not self.product
                    and self.g.valid(self.u)):
                action=dict(self.j.get("action",self.id,required=True).data,state=state,
                            effects=self.effects,pending=self.pending,**outcome)
                raw_timeout=_timeout_packet(action)
                if raw_timeout is not None and (action["call"] is None or
                        self.u["provider"]=="deepseek" and self.u["mode"]=="tools"):
                    proof["timeout"]=timeout_proof(action,raw_timeout)
                    if action["effects"] and self.web_observations:
                        proof["web_observations"]=self.web_observations
            receipt = await self.audit(state,**outcome,**proof)
        if "timeout" in proof:
            return self.checked_result(receipt, raw_timeout)
        if "denial" in proof:
            return self.checked_result(receipt, self.denial)
        if self.expired_output:
            value = canonical(dict(source="sandbox", stale=True, action=self.id, rc=report.rc,
                              stdout=self.expired_output))
            if len(value.encode())<=8192:
                await self.g.inbox.receive(Observation("past.command",self.id,1,self.j.clock(),
                    value,self.j._domain,threads=(self.u["thread"],),refs=(receipt,)))
        if state not in ("finished", "failed") or report is None:
            if state=="unknown":
                await self.g.control("force")
            return Result(125, stderr="Sandbox effect withheld: "+str(reason)).raw()
        # A transport may acknowledge an already admitted post after the worker
        # deadline. Record its exact result without buying a second deadline.
        # The message loop checks the full guard before every subsequent part.
        if state == "failed" or not (report.final or self.delta):
            return self.checked_result(receipt, report.raw())
        self.check_publication()
        if state=="finished":
            handoff = bool(report.final and not self.delta)
            if handoff:
                self.delta = {"note": report.final if self.g.grant.native_history else limited(report.final.encode(),8192)}
            if self.delta:
                await self.b.validate_evidence(self.u)
                self.check_publication()
                if "evidence" in self.delta:
                    from .cwm_scope import check_worker_citations
                    check_worker_citations(self, self.delta["evidence"], finished=True)
                # Request-specific stream fences do not accumulate in the working set.
                versions = {key: version for key, version in self.u["readset"].items()
                            if not key.startswith(WITHDRAWAL_PREFIX)}
                await asyncio.to_thread(Threads(self.j).revise, self.u["thread"], self.u["revision"],
                    self.delta, unit=self.u["request"], receipts=(receipt,), versions=versions,
                    handoff=handoff, impression_refs=self.recalled_experiences,
                    note_inputs=list(self.note_inputs.values()) if self.note_inputs else None,
                    pending_inputs=self.g.inbox.deps.pending)
        return report.raw()
