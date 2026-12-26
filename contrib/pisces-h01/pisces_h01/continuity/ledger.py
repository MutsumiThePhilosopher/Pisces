"""Durable permits, immutable receipts and conservative reservations. No implicit retries."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ..codec import Rejected, fields, hashed, name, one, require, uid
from .journal import change, integer, uuid4
from .threads import Threads
from . import restart_review

PENDING = ("reserved", "running", "cancelling", "unknown")
USAGE_KEYS = ("in_tok", "out_tok", "think_tok", "cached", "uncached", "cache_write")
TERMINALS = ("completed", "cancelled", "failed", "rejected", "unknown")


def lost_terra(r):
    """A lost compat process proves neither remote termination nor a zero charge."""
    return bool(r and r.get("provider") == "codex" and r.get("state") == "unknown"
                and r.get("reason") == "compat_lost" and r.get("remote_end") is False
                and r.get("harness_end") is False and r.get("result_hash") == hashed([None, ()])
                and all(k in r and r[k] is None for k in
                        ("calls", "usage", "retries", "activity_hash", "first_ms", "protocol")))


# One sealed retry notification. These digests identify existing evidence,
# never an error string or a class of otherwise retryable requests.
RETRY_RECEIPT = "85f7ee6b68627bc9feb9486a46c1b3bff9843845048556ccf3edfa1fecf4be1c"
RETRY_PROOF = "77eabb0b3a49b6588985a3c342c961e6ebf208124426af83f86364fb6793976a"
RECAP_UNTIL_MS = 1797897600000


def _empty_terra(r, reason, notices):
    """Check an acknowledged, output-free cold Terra submission."""
    if not isinstance(r, dict):
        return False
    proto = r.get("protocol")
    return bool(
        r.get("provider") == "codex" and r.get("state") == "unknown"
        and r.get("reason") == reason and r.get("remote_end") is False
        and r.get("harness_end") is True and r.get("effort_basis") == "request_ack"
        and r.get("effort") == "high" and type(r.get("retries")) is int and r["retries"] == notices
        and all(k in r and r[k] is None for k in ("calls", "first_ms", "usage"))
        and r.get("result_hash") == hashed([None, ()])
        and isinstance(r.get("activity_hash"), str) and len(r["activity_hash"]) == 64
        and type(proto) is dict
        and set(proto) == {"capacity", "effort_field", "input_kind", "usage_basis", "wire_bytes"}
        and proto["effort_field"] == "turn/start.effort" and proto["usage_basis"] == "ephemeral"
        and proto["input_kind"] == "cold" and type(proto["wire_bytes"]) is int and proto["wire_bytes"] > 0
        and type(proto["capacity"]) is dict
    )


def recap_timeout(r):
    return _empty_terra(r, "idle_timeout", 0)


def retry_notice(r):
    return (_empty_terra(r, "provider_internal_retry", 1) and hashed(r) == RETRY_RECEIPT
            and r["protocol"]["capacity"].get("effective_tokens") == 400000)


def recap_input(u):
    """Use the existing digest of the native prompt, without keeping another copy."""
    parts = u.get("manifest", {}).get("included", ())
    hashes = [p.get("hash") for p in parts if p.get("kind") == "native"]
    if len(hashes) == 1 and isinstance(hashes[0], str) and len(hashes[0]) == 64:
        return hashes[0]
    return None


def _auxiliary(u, check, role="recap"):
    r = u.get("receipt")
    return bool(u.get("role") == role and check(r) and recap_input(u)
                and u.get("inactivity_ms") == 63000 and u.get("receive") == 2048
                and u.get("effort") == "high" and u.get("retry_of") is None
                and u["manifest"].get("capacity") == r["protocol"]["capacity"])


def idle_recap(u):
    return _auxiliary(u, recap_timeout)


def interrupted_recap(u):
    return _auxiliary(u, retry_notice) and u.get("cancel_at") is None


def response_notice(r):
    return (_empty_terra(r, "provider_internal_retry", 1)
            and r["protocol"]["capacity"].get("effective_tokens") == 400000)


def interrupted_response(u):
    return interrupted_auxiliary(u, "responder")


def interrupted_auxiliary(u, role):
    return (_auxiliary(u, response_notice, role) and u.get("cancel_at") is None
            and not any(u.get(k) for k in ("response", "partial", "tools")))


def quarantined(u):
    """Only the journal owner can write this disposition. It is never a wire receipt."""
    if u.get("state") != "quarantined":
        return False
    from .policy import TERRA_HOLD
    r = u.get("receipt")
    q = u.get("quarantine")
    if type(q) is not dict:
        return False
    if "notes" in q or "responder" in q:
        role = "notes" if "notes" in q else "responder"
        approved = interrupted_auxiliary(u, role) and restart_review.for_proof(q) is not None
    else:
        approved = (lost_terra(r) and u.get("role") == "monolith" and "recap" not in q
                    or (idle_recap(u) or interrupted_recap(u) and hashed(q) == RETRY_PROOF)
                    and q.get("recap") is True and q.get("sent") == 0)
    return bool(u.get("accounting") == "unknown"
                and q.get("schema") == "pisces.terra-hold/1" and q.get("hold") == TERRA_HOLD
                and q.get("receipt") == hashed(r) and approved
                and all(u.get(k) == q.get(k) == r.get(k) for k in ("grant", "epoch", "request"))
                and all(u.get(k) == r.get(k) for k in ("provider", "generation", "model")))


class GenerationDrain(Rejected):
    """Trusted pre-writer rejection, never a provider error-text classification."""


def generation_binding(activity):
    e=activity.e
    return (e["request"],e["grant"],e["epoch"],e["generation"],
            tuple(e["fence"]),e["payload_hash"])


def generation_drain_witness(activity):
    return (activity.gate.active is activity and not activity.presented and
            getattr(activity,"generation_drained",None)==generation_binding(activity))


def generation_release(activity):
    """Called only at a verified pre-generation writer fence, after normal authority checks."""
    activity.gate.controls.check(activity.e["role"],activity.e["fence"])
    require(activity.gate.active is activity and not activity.stopped,"stale_outgoing")
    if activity.gate.draining and not activity.presented:
        # Request-local evidence, not a second lifecycle state or a provider
        # error string. In particular, the generation and fence cannot move.
        activity.generation_drained=generation_binding(activity)
        raise GenerationDrain("drain_before_generation")


def usage(values):
    if values is None:
        return None
    fields(values, (), USAGE_KEYS)
    result = {k: integer(x) for k, x in values.items() if x is not None}
    for field, parent in (("think_tok", "out_tok"), ("cached", "in_tok"), ("uncached", "in_tok"),
                          ("cache_write", "in_tok")):
        if field in result and parent in result:
            require(result[field] <= result[parent], "usage_breakdown")
    if {"cached", "uncached", "in_tok"} <= result.keys():
        require(result["cached"]+result["uncached"] == result["in_tok"], "cache_accounting")
    return result or None


class Cumulative:
    """Codex total can span multiple turns. Never assign a historic total to a fresh resume."""
    def __init__(self, baseline=None, *, fresh=False):
        self.prior = usage(baseline) if baseline is not None else ({} if fresh else None)
        self.closed = {}
        self.samples = {}

    def note(self, activity, total, *, last=None):
        require(activity not in self.closed, "late_total")
        current, part = usage(total), usage(last)
        require(current and {"in_tok", "out_tok"} <= current.keys(), "incomplete_total")
        previous = self.samples.get(activity, (self.prior, None))[0]
        if previous is not None:
            require(all(current[k] >= previous[k] for k in previous if k in current),
                    "decreasing_total")
        if part:
            require(all(part[k] <= current[k] for k in part if k in current), "last_total")
        self.samples[activity] = (current, part)

    def finish(self, activity):
        if activity in self.closed:
            return self.closed[activity]
        total, _ = self.samples.pop(activity, (None, None))
        result = None
        if total is not None and self.prior is not None:
            result = usage({k: total[k]-self.prior.get(k, 0) for k in total
                            if not self.prior or k in self.prior})
        self.prior = total
        self.closed[activity] = result
        return result


@dataclass(frozen=True)
class Receipt:
    request: str
    grant: str
    epoch: int
    generation: int
    provider: str
    model: str
    state: str
    effort: str | None
    activity: str | None
    usage: dict | None
    response: str | None = None
    tools: tuple = ()
    reason: str | None = None
    calls: int | None = None
    remote_end: bool = True
    harness_end: bool = True
    first_ms: int | None = None
    retries: int | None = None
    effort_basis: str = "simulated"
    protocol: dict | None = None

    def wire(self):
        one(self.effort_basis, ("simulated", "request_ack", "verified", "unknown"))
        if self.protocol is not None:
            fields(self.protocol, (), ("usage_basis","tail","segment","counts","manifest",
                                       "rollover","capability","presentation","result","retry_after",
                                       "wire_bytes","response_wire_bytes","input_kind","effort_field","capacity","prefix","context_budget"))
            if "context_budget" in self.protocol:
                budget=self.protocol["context_budget"]
                fields(budget,("wire_bytes","max_input_bytes","context_window_tokens",
                               "reserve_output_tokens","nominal_input_tokens",
                               "estimated_input_tokens","cold_from_bytes"))
                for value_ in budget.values():
                    if value_ is not None:
                        integer(value_)
        # No raw completion, reasoning stream, native endpoint or rollout goes to the ledger.
        return dict(request=uid(self.request), grant=uid(self.grant), epoch=integer(self.epoch, 1),
                    generation=integer(self.generation, 1), provider=name(self.provider),
                    model=name(self.model), state=one(self.state, TERMINALS), effort=self.effort,
                    activity_hash=hashed(self.activity) if self.activity else None,
                    usage=usage(self.usage), result_hash=hashed([self.response, self.tools]),
                    reason=name(self.reason) if self.reason else None, calls=self.calls,
                    remote_end=self.remote_end, harness_end=self.harness_end,
                    first_ms=self.first_ms, retries=self.retries, effort_basis=self.effort_basis,
                    protocol=self.protocol)


def bound_receipt(packet, state, *, effective=None, **kwargs):
    e = packet.envelope
    return Receipt(e["request"], e["grant"], e["epoch"], e["generation"], e["provider"],
                   e["model"], state, effective, **kwargs)


def metered_refusal(r, receive):
    """A complete, billed model refusal with no payload to apply.

    A provider error string alone is never terminal proof. Match the two
    adapters' actual receipt shapes, including the independent cache split
    used to settle the monetary reservation. Never buy a retry here.
    """
    usage = r.get("usage") or {}
    protocol = r.get("protocol") or {}
    if not (r.get("state") == "rejected" and r.get("remote_end") and r.get("harness_end")
            and r.get("retries") == 0 and r.get("activity_hash")
            and r.get("effort_basis") == "request_ack" and r.get("effort")
            and r.get("result_hash") == hashed([None, ()])
            and usage.get("in_tok", 0) > 0 and 0 < usage.get("out_tok", 0) <= receive):
        return False
    reason = r.get("reason")
    if r.get("provider") == "codex":
        return (protocol.get("usage_basis") == "ephemeral" and r.get("calls") is None
                and (reason in ("one_output", "reply_rejected")
                     or reason=="idle_timeout" and protocol.get("tail")=="idle_completed"))
    return (r.get("provider") == "deepseek" and protocol.get("usage_basis") == "response"
            and r.get("calls") == 1 and "cached" in usage and "uncached" in usage
            and usage["cached"] + usage["uncached"] == usage["in_tok"]
            and (protocol.get("tail"), reason) in (
                ("stop", "empty_response"),
                ("content_filter", "incomplete_content_filter"),
                ("insufficient_system_resource", "incomplete_insufficient_system_resource")))


def unknown(packet, reason, **kwargs):
    return bound_receipt(packet, "unknown", reason=reason, activity=kwargs.pop("activity", None),
                         usage=kwargs.pop("usage", None), remote_end=False, harness_end=False, **kwargs)


class Ledger:
    def __init__(self, journal, controls, *, admit=None):
        self.j, self.controls, self.grant = journal, controls, controls.grant
        self.admit = admit

    def _units(self, *, before_reservation=None):
        # Journal reduction replaces frozen records. Snapshot references once,
        # without materializing every historical manifest at each admission.
        # As in View.items(), callers making a decision hold the journal lock.
        snapshot = {k: row for (kind, k), row in self.j.records.copy().items() if kind == "unit"}
        # A packet's self-view describes the ledger before its own booking.
        # The comparison never changes the booked unit or admission capacity.
        row = snapshot.get(before_reservation)
        if (row and row.data["grant"] == self.grant.id and row.data["state"] == "reserved"
                and row.data.get("presented") is None):
            del snapshot[before_reservation]
        return snapshot

    @staticmethod
    def _pending(u):
        # Unsettled units from older grants must still block admission.
        return u["state"] in PENDING or u["state"] == "quarantined" and not quarantined(u)

    def current(self):
        return {k: deepcopy(r) for k, r in self._units().items() if r.data["grant"] == self.grant.id}

    def remaining(self, *, before_reservation=None):
        used = sum(r.data["grant"] == self.grant.id
                   for r in self._units(before_reservation=before_reservation).values())
        return self.grant.calls-used

    def budget_risk(self, *, before_reservation=None):
        if not self.grant.calls:
            return None
        return 1. - self.remaining(before_reservation=before_reservation) / self.grant.calls

    def pending(self):
        return {k: deepcopy(r) for k, r in self._units().items() if self._pending(r.data)}

    def report(self, *, before_reservation=None):
        snapshot = self._units(before_reservation=before_reservation)
        rows = [r.data for r in snapshot.values() if r.data["grant"] == self.grant.id]
        remaining = self.grant.calls-len(rows)
        pending = [k for k, r in snapshot.items() if self._pending(r.data)]
        providers = {}
        for k, b in self.grant.backends.items():
            units = [u for u in rows if u["provider"] == k]
            meters = [u["receipt"]["usage"] or {} for u in units if u.get("receipt")]
            providers[k] = dict(limit=b.limit, units=len(units), left=b.limit-len(units),
                                unsettled=sum(u["accounting"] not in ("known","withdrawn") for u in units),
                                known={field: sum(m[field] for m in meters if field in m)
                                       for field in USAGE_KEYS if any(field in m for m in meters)},
                                billed=sum(u.get("amount") or 0 for u in units)
                                       if all(u.get("amount") is not None for u in units) else None,
                                committed=sum(u["amount"] if u.get("amount") is not None
                                              else u.get("held") or 0 for u in units)
                                          if b.tariff is not None else None)
            if k=="codex" and self.grant.terra_spent is not None:
                from .policy import TERRA_HOLD,TERRA_TOTAL
                lane=providers[k]
                used=self.grant.terra_spent+sum(
                    (u["receipt"]["usage"]["in_tok"]+u["receipt"]["usage"]["out_tok"]
                     if u["accounting"]=="known" else
                     0 if u["accounting"]=="withdrawn" else TERRA_HOLD) for u in units)
                lane.update(tokens=used,prior=self.grant.terra_spent,max_tokens=TERRA_TOTAL)
                if used+TERRA_HOLD>TERRA_TOTAL or lane["unsettled"]:
                    lane.update(left=0,token_blocked=True)
            if k=="deepseek" and self.grant.flash_paid_micro is not None:
                lane=providers[k]
                lane["prior"]=self.grant.flash_paid_micro
                lane["committed"]+=lane["prior"]
                lane["left"]=min(remaining,lane["left"])
                if (lane["unsettled"] or
                        lane["committed"]+b.price(b.max_input,b.max_output)>b.cost_cap):
                    lane["left"]=0
                    lane["money_blocked"]=True
        return dict(grant=self.grant.id, limit=self.grant.calls, used=len(rows),
                    remaining=remaining, pending=pending, providers=providers)

    def capacity(self, provider, receive=None):
        """Shared current feasibility; no reservation or refund is made here.

        Call under the journal lock for an atomic decision. An unknown receive
        at prelaunch only checks known lane constraints, never guesses cost.
        """
        require(not self.grant.scheduling.h02_local_only,"h02_local_only")
        require(self.remaining() > 0 and not self.pending(), "permit_unavailable")
        b = self.grant.backends[provider]
        account = self.report()["providers"][provider]
        require(account["left"] > 0, "provider_exhausted")
        held = None if receive is None else b.price(b.max_input, receive)
        if receive is not None and b.cost_cap is not None:
            require(held is not None and account["committed"]+held <= b.cost_cap,
                    "cost_reservation")
        require(self.rate_ready(provider), "rate_limit")
        return held

    def rate_ready(self, provider, *, before_reservation=None):
        interval = self.grant.backends[provider].minimum_interval_ms
        if not interval:
            return True
        last = max((row.data["reserved_at"] for row in self._units(before_reservation=before_reservation).values()
                    if row.data["grant"] == self.grant.id and row.data["provider"] == provider), default=None)
        return last is None or self.j.clock() >= last + interval

    def reserve(self, packet, arbitration, scheduler_state, *, read_loan=None,routing=None):
        require(not self.grant.scheduling.h02_local_only,"h02_local_only")
        e, m, g = packet.envelope, packet.manifest, self.grant
        self.controls.check(e["role"], e["fence"])
        require(g.id == e["grant"] == self.j.grant and self.j.epoch == e["epoch"]
                and self.j.control.root == e["identity"] and e["policy"] == g.fingerprint,
                "wrong_grant")
        b = g.backends[e["provider"]]
        from .common_workspace import policy_bound
        policy_bound(g,m)
        packet.validate(b)
        require(self.remaining() > 0 and not self.pending(), "permit_unavailable")
        require(not self.j.get("unit", e["request"]), "duplicate_request")
        prev = self.j.get("grant", g.id)
        require(not prev or (prev.data["fingerprint"] == g.fingerprint
                and prev.data["epoch"] == e["epoch"]), "grant_reuse")
        if e["retry_of"]:
            prior = self.j.get("unit", uid(e["retry_of"]), required=True)
            require(prior.data["state"] in ("failed", "rejected") and
                    prior.data["thread"] == e["thread"], "retry_not_reconciled")
        held = self.capacity(b.provider,e["receive"])
        t, _ = Threads(self.j).get(e["thread"])
        require(t.version == e["revision"], "stale_revision")
        phase = self.j.get("focus", g.id)
        entry = dict(e, schema="pisces.compute_unit.v2", state="reserved", accounting="reserved",
                     permit=uuid4(), lease=uuid4(), reserved_at=self.j.clock(),
                     held=held, receipt=None, manifest=m)
        update = [change("unit", e["request"], None, entry),
                  change("focus", g.id, phase, scheduler_state),
                  change("grant", g.id, prev, dict(fingerprint=g.fingerprint,
                         used=g.calls-self.remaining()+1, epoch=e["epoch"]))]
        # The event-loop admission check is speculative: drain can arrive
        # while this worker computes the quote or waits for the journal lock.
        # Recheck at the reservation's serialized journal commit boundary.
        # A previously committed reservation is not retroactively refunded.
        with self.j._mutex:
            self.controls.check(e["role"],e["fence"])
            require(self.admit is None or self.admit(),"drain_before_admission")
            self.capacity(b.provider,e["receive"])
            if read_loan:
                read_loan.check(read_loan.owner.g,envelope=e,manifest=m)
            history_refs=[]
            if (routing is not None and g.scheduling.measured_routing and
                    (set(m["domains"])=={"synthetic"} or g.research_inbox
                     and set(m["domains"])<=set(b.domains))):
                current,work=Threads(self.j).get(e["thread"])
                if routing["guard"]==dict(thread=current.ref,workset=work.ref):
                    entry["routing"]={k:v for k,v in routing.items() if k!="guard"}
                    update[0]=change("unit",e["request"],None,entry)
                    history_refs=[ref for v in routing.get("observed",{}).values() for ref in v["refs"]]
                    if g.research_inbox and any(not set(self.j.events[ref]["domains"])<=set(m["domains"])
                                                for ref in history_refs):
                        # Do not import another domain's evidence into this reservation.
                        entry["routing"].pop("observed",None)
                        history_refs=[]
                        update[0]=change("unit",e["request"],None,entry)
            return self.j.emit("compute.reserved", update, list(dict.fromkeys([t.ref, *m["refs"],*history_refs])),
                               dict(request=e["request"], arbitration=arbitration), domains=m["domains"])

    def start(self, packet, candidates, inbox, wire_hash, *, ticket=None):
        """Provider accepted bytes for delivery. This does not imply semantic use."""
        e, m = packet.envelope, packet.manifest
        before = self.j.get("unit", e["request"], required=True)
        require(before.data["state"] in ("reserved", "cancelling")
                and before.data["payload_hash"] == e["payload_hash"], "already_started")
        now = self.j.clock()
        state = "running" if before.data["state"] == "reserved" else "cancelling"
        x = dict(before.data, state=state, presented=now, wire_hash=wire_hash, mirror=ticket)
        changes = []
        if not m.get("side_draft"):
            if candidates:
                cursor, replayed = inbox.presentation(e["thread"], m["shown"], candidates, revision=e["revision"])
                changes.append(cursor)
                if replayed:
                    x["replayed_samples"] = replayed
                if self.grant.event_dm:
                    changes.extend(inbox.event_presentations(e["request"], m["shown"], candidates))
            from .workspace import presentations
            changes.extend(presentations(self.j, e, m))
            from . import feedback
            changes.extend(feedback.presentations(self.j,e,m))
        changes.insert(0, change("unit", e["request"], before, x))
        return self.j.emit("input.presented", changes, [before.ref], dict(request=e["request"],
                           received_by_adapter=now, inputs=[] if m.get("side_draft") else m["shown"], hash=wire_hash))

    def cancel(self, request):
        row = self.j.get("unit", request, required=True)
        if row.data["state"] not in ("reserved", "running"):
            return False
        self.j.emit("compute.cancel", [change("unit", request, row, dict(row.data,
                    state="cancelling", cancel_at=self.j.clock()))], [row.ref], dict(request=request))
        return True

    def settle(self, receipt, elapsed_ms, focus=None, *, local_stop=False):
        raw = receipt.wire()
        req = receipt.request
        row = self.j.get("unit", req, required=True)
        old = row.data
        require(all(raw[k] == old[k] for k in
                    ("request", "grant", "epoch", "provider", "model", "generation")), "wrong_receipt")
        if old["receipt"] == raw:
            return row
        require(old["state"] in PENDING, "conflicting_receipt")
        require(old["state"] != "unknown" or raw["state"] != "unknown", "second_unknown")
        require(type(raw["harness_end"]) is bool and type(raw["remote_end"]) is bool,
                "terminal_proof")
        if raw["calls"] is not None:
            integer(raw["calls"])
        if raw["retries"] is not None:
            integer(raw["retries"])
        if raw["first_ms"] is not None:
            integer(raw["first_ms"])
        measured = raw["usage"]
        status = raw["state"]
        if not raw["remote_end"] or not raw["harness_end"]:
            status = "unknown"
        elif status == "completed":
            require(old.get("presented") is not None, "no_presentation")
            if old.get("cancel_at") is not None or raw["effort"] != old["effort"]:
                status = "rejected"
            if not measured or not (0 < measured.get("out_tok", 0) <= old["receive"]):
                status = "rejected"
        known = measured is not None and {"in_tok", "out_tok"} <= measured.keys()
        amount = None
        b = self.grant.backends.get(raw["provider"])
        if known and status!="unknown" and raw["grant"] == self.grant.id and b and b.model == raw["model"]:
            if measured.get("cached") is not None or b.input_price == b.cache_price:
                amount = b.price(measured["in_tok"], measured["out_tok"], measured.get("cached", 0))
        event = ("compute.reconciled" if old["state"]=="unknown" else
                 "compute.unknown" if status=="unknown" else "compute.terminal")
        x = dict(old, state=status, receipt=raw, ended_at=self.j.clock(),
                 elapsed_ms=integer(elapsed_ms), accounting=("partial" if measured else "unknown")
                 if not known or status=="unknown" else "known", amount=amount)
        snapshot_changed = raw["reason"] == "changed_before_send" and old["state"] == "reserved"
        stopped_locally = (local_stop and raw["reason"] == "stopped_before_send"
                           and old["state"] in ("reserved", "cancelling"))
        if (status == "rejected" and raw["calls"] == 0 and not measured and old.get("presented") is None
                and not raw["activity_hash"] and raw["remote_end"] and raw["harness_end"]
                and (snapshot_changed or stopped_locally)):
            x.update(accounting="withdrawn",amount=0 if b.tariff else None)
        updates = [change("unit", req, row, x)]
        if focus is not None:
            prior = self.j.get("focus", self.grant.id, required=True)
            require(old["grant"] == self.grant.id and old["epoch"] == self.j.epoch and
                    prior.data["count"] == focus["count"], "focus_epoch")
            updates.append(change("focus", self.grant.id, prior, focus))
        self.j.emit(event, updates, [row.ref],
                    dict(request=req, state=status, late=old["epoch"] != self.j.epoch))
        return self.j.get("unit", req, required=True)

    def recover(self):
        """An owner change is neither a refund nor cancellation evidence."""
        for unit, row in self.pending().items():
            if row.data["epoch"] == self.j.epoch or row.data["state"] == "unknown":
                continue
            self.j.emit("compute.unknown", [change("unit", unit, row, dict(row.data, state="unknown",
                        accounting="unknown", ended_at=None))], [row.ref], dict(reason="ownership_loss"))
