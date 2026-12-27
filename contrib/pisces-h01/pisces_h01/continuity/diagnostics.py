"""Redacted operator views of a verified journal. Never run a model, tool or projection writer."""
from __future__ import annotations

from collections import Counter

from ..codec import Rejected,hashed,one,parse,require,uid
from . import DOMAINS,PROVIDERS,ROLES
from .journal import digest,integer
from .ledger import usage
from .threads import Threads,LISTS,SCALARS

VIEWS=("threads","inspect-thread","inspect-session","inspect-unit","explain-focus",
       "explain-provider","migration-report","inspect-context","jobs","replay")
SECTIONS=("native","workset","horizon","versions","delta","broadcast","communication",
          "paired_feedback","tool_feedback")
MODE=("codex_ephemeral","codex_session","text","tools")
COMMAND_FAULTS = {
    2: frozenset(("usage", "text_filename", "file_pair", "private_wake_only", "not_configured", "literal_message",
                  "communication_denied", "standalone_message", "outbound_filter", "stale_message",
                  "missing_field", "unexpected_field", "invalid_json", "range")),
    75: frozenset(("writer_busy", "backlog", "published_backlog", "proposal_backlog")),
}
CONTINUITY_REFUSALS = frozenset(("communication_denied", "defer_not_authorized",
    "initiative_suspended", "literal_message", "message_parts", "no_correspondence",
    "no_handoff", "outbound_filter", "plain_text_only", "stale_message"))
REPORTED_COMMAND_FAULTS = CONTINUITY_REFUSALS.union(*COMMAND_FAULTS.values())


def reported_command_fault(rc, stderr):
    """Recognize a bounded machine error; stderr is a report, not authority."""
    if rc not in COMMAND_FAULTS or type(stderr) is not str or len(stderr) > 160:
        return None
    if rc == 75 and stderr.startswith("request refused ("):
        reason = stderr.removeprefix("request refused (").partition(")")[0]
        hint = "continuity share --help" if reason == "literal_message" else "continuity help"
        if reason in CONTINUITY_REFUSALS and stderr == f"request refused ({reason}). See {hint}.\n":
            return reason
        return None
    try:
        data = parse(stderr.encode(), 256)
    except (Rejected, UnicodeError):
        return None
    if type(data) is not dict or data.keys() != {"error"} or type(data["error"]) is not str:
        return None
    return data["error"] if data["error"] in COMMAND_FAULTS[rc] else None


def known(value,options):
    return value if value in options else "other"


def counter(items,choices):
    return dict(Counter(known(x,choices) for x in items))


def nullable(n):
    return integer(n) if n is not None else None


def last(view,collection,ident):
    if ident:
        return view.get(collection,uid(ident),required=True)
    rows=view.items(collection).values()
    require(rows,"empty_view")
    return max(rows,key=lambda x:view.events[x.ref]["seq"])


def describe_thread(view,tid,details):
    t,w=Threads(view).get(tid)
    m=w.data["material"]
    row=dict(id=uid(tid),state=t.data["state"],revision=t.version,work_revision=w.version,
             branches={k:len(m[k]) for k in LISTS if k in m},waiting=len(t.data["waiting"]),
             related=len(t.data["related"]),last_semantic=t.data["last_semantic"] is not None)
    if details:
        # Expose positions and provenance, never a quote or a hash of a short personal note.
        row.update(ref=uid(t.ref),work_ref=uid(w.ref),origins=len(w.data["origins"]),
                   fields=[k for k in SCALARS if m.get(k)],coverage=len(w.data["coverage"]),
                   unavailable=len(w.data["unavailable"]),artifacts=len(w.data["artifacts"]),
                   receipts=len(w.data["receipts"]),lineage=list(map(uid,t.data["lineage"])),
                   sessions=[dict(id=uid(s.data["id"]),provider=one(s.data["provider"],PROVIDERS),
                         role=one(s.data["role"],ROLES),generation=integer(s.data["generation"],1))
                         for s in view.items("session").values() if s.data["thread"]==tid],
                   recovery="portable_workset_only")
    return row


def session_info(view,ident):
    rows=sorted(view.items("session").values(),key=lambda x:view.events[x.ref]["seq"],reverse=True)
    record=next((r for r in rows if not ident or r.data["id"]==ident),None)
    s=record.data if record else None
    # The session projection is keyed by (thread,role). Retired generations
    # must still be addressable by their recorded id after a transfer.
    if not s and ident:
        for sid in reversed(view.order):
            kind=view.events[sid]["kind"]
            if kind.startswith("session.") or kind=="migration.committed":
                s=next((x["data"] for x in view.detail(sid)["changes"]
                        if x["collection"]=="session" and x["data"]["id"]==ident),None)
                if s:
                    break
    require(s,"session_missing")
    mode=one(s["mode"],MODE)
    checkpoint=s.get("checkpoint") or {}
    own=[u.data for u in view.items("unit").values() if u.data["session"]==s["id"]]
    events=[((u.get("receipt") or {}).get("protocol") or {}) for u in own]
    compact=any(x.get("rollover")=="compaction" for x in events) or any(
        (u.get("receipt") or {}).get("reason")=="compacted_during_turn" for u in own)
    return dict(id=uid(s["id"]),thread=uid(s["thread"]),role=one(s["role"],ROLES),
                latest_binding=record is not None,
                provider=one(s["provider"],PROVIDERS),generation=integer(s["generation"],1),
                epoch=integer(s["epoch"],1),synced=integer(s["synced"]),revision=integer(s["revision"]),
                last_recorded=known(s["status"],("cold","warm","invalid","retired","reconciling")),
                mode=mode,reason=known(s.get("rollover"),(None,"owner_or_policy_change","migration")),
                units=len(own),last_segment=nullable(checkpoint.get("sequence")) if mode=="tools" else None,
                rollovers=counter((x["rollover"] for x in events if x.get("rollover")),
                       ("context_boundary","expired","scope_changed","feedback_incomplete","compaction",
                        "retention_expired","segment_age","source_withdrawn","transport_uncertain","resume_unverified")),
                protocol_retention={"tools":"volatile","text":"none","codex_ephemeral":"ephemeral",
                                    "codex_session":"operator_checkpoint"}[mode],
                live_resume_verified=False,compaction="observed" if compact else "unknown",
                portable=bool(view.get("workset",s["thread"])))


# Diagnostic strings come only from this catalog. Unknown errors and arbitrary
# model, tool, transport and filesystem details never enter the report.
REFUSALS=("pending_revision","action_stale","stale_at_proposal","unstarted_recovered","unconfirmed_worker","tool_expired",
          "job_interrupted","command_error","outside_stage","permission","resource_changed",
          "workspace_changed","readset_changed","effect_denied","tool_timeout","tool_budget_boundary",
          "tool_continuation_withheld","tool_binding","stale_tool","unknown_tool","feedback_authority",
          "unverified_tool","unbound_tool_error","function_order","tool_receipt_order","read_denied",
          "read_too_large","prose","duplicate_action","stage_size","stage_type","stage_entries",
          "stage_link","stage_quota","protected_name","protected_file","file_conflict","file_readset_changed",
          "parent_conflict","create_conflict","changes_limit","deletion_denied","secret","sensitive_text",
          "secret_like","private_data","secret_material","workset_full","stale_revision","stale_action",
          "not_runnable","feedback_scope","export_denied","focus_unavailable","not_permitted","cancelled",
          "tool_pending","job_cancelled","admission_failure","provider_response","operation_denied",
          "unusable_result","correction_withheld","not_admitted","time_margin","budget_exhausted",
          "request_size","not_owner","readset_stale","read_limit","duplicate_call","tool_feedback",
          "final_size","proposal_required","invalid_json","policy","invalid_reference","rejected",
          "outbound_filter","changed_primary","feedback_expired","stale_message","plain_text_only",
          "tool_job","missing_handler","missing_call","input_too_large","invalid_boundary",
          "string","json_size","malformed","invalid_shape","memory_id","missing_field","unexpected_field",
          "TypeError","ValueError","KeyError","AssertionError","PermissionError","TimeoutError",
          "OverflowError","FileNotFoundError","AttributeError","UnicodeDecodeError","OSError","RuntimeError")


def service(view,u):
    item=view.get("service",u["segment"])
    if not item:
        return None
    x=item.data
    require(x["thread"]==u["thread"] and x["owner"]==u["epoch"],"service_mismatch")
    code=x.get("code")
    return dict(state=known(x["state"],("active","closed")),role=one(x["role"],ROLES),
        code=code if type(code) is int and -255<=code<=255 else None,
        terminal=known(x.get("reason"),(None,"local_final","stale","budget","drain","yield",
           "time_margin","proposal_rejected","output_limit","failed","revoked","cancelled","unknown",
           "rejected")),units=len(x.get("units",[])),jobs=len(x.get("jobs",[])),
        errors=counter(x.get("errors",[]),REFUSALS))


def unit_info(view,u):
    m=u["manifest"]
    require(hashed(m)==u["manifest_hash"] and m["hash"]==u["payload_hash"],"unit_manifest")
    r=u.get("receipt") or {}
    p=r.get("protocol") or {}
    events=[e.data for k,e in view.items("access").items() if k.startswith("steer.")
            and e.data["request"]==u["request"]]
    return dict(request=uid(u["request"]),session=uid(u["session"]),revision=integer(u["revision"],1),
        thread=uid(u["thread"]),role=one(u["role"],ROLES),provider=one(u["provider"],PROVIDERS),
        epoch=integer(u["epoch"],1),sequence=integer(u["seq"]),generation=integer(u["generation"],1),
        segment=uid(u["segment"]),protocol_segment=nullable(p.get("segment")) if u["provider"]=="deepseek" else None,
        state=known(u["state"],("completed","reserved","running","cancelled","cancelling","rejected",
                                "failed","unknown","refused","quarantined")),
        effort=one(u["effort"],("high","max")),receive=integer(u["receive"],1),
        reserved=integer(u["reserved_at"]),presented=nullable(u.get("presented")),
        cancelled=nullable(u.get("cancel_at")),end=nullable(u.get("ended_at")),
        first_ms=nullable(r.get("first_ms")),elapsed_ms=nullable(u.get("elapsed_ms")),
        accounting=known(u["accounting"],("known","unknown","partial","withdrawn","reserved","not_submitted")),
        usage=usage(r.get("usage")),calls=nullable(r.get("calls")),retries=nullable(r.get("retries")),
        remote_end=r.get("remote_end") is True,harness_end=r.get("harness_end") is True,
        service=service(view,u),
        steering=dict(states=counter((x["state"] for x in events),
             ("requested","accepted","unknown","raced","unsupported","presented","missed")),
             effects=sum(x.get("first_observed_effect_at") is not None for x in events),
             semantic_use="unknown"),
        manifest=dict(hash=digest(u["manifest_hash"]),payload=digest(m["hash"]),bytes=integer(m["bytes"]),
            adapter_wire=digest(u["wire_hash"]) if u.get("wire_hash") else None,
            read_test=m["read_test"] is True,domains=[one(x,DOMAINS) for x in m["domains"]],
            work_revision=integer(m["work_revision"],1),reference_count=len(m["refs"]),
            shown=len(m["shown"]),broadcast_bytes=integer(m["broadcast_bytes"]),
            included=counter((x["kind"] for x in m["included"]),SECTIONS),
            omitted=counter((x["kind"] for x in m["omitted"]),SECTIONS),
            omitted_reasons=counter((x["why"] for x in m["omitted"]),("role","ablation","capacity")),
            first_references=[uid(x) for x in m["refs"][:12]],
            read_dependencies=len(u["readset"]),unshown_relevant=bool(m["unshown_relevant"])))


def context(view,u):
    manifest=unit_info(view,u)["manifest"]
    rows=[]
    shown=u.get("presented")
    for ident in u["manifest"]["shown"]:
        row=view.get("inbox",uid(ident),required=True)
        item=row.data
        source=known(item["observation"]["source"],("paired.dm","past.command","world","memory",
                     "prediction","action","command","runtime","clock"))
        when=integer(item["received"])
        rows.append(dict(id=ident,source=source,ordinal=integer(item["ordinal"],1),received=when,
            presented=shown,wait_ms=shown-when if shown is not None and shown>=when else None))
    broadcast=[]
    for part in u["manifest"]["included"]:
        if part["kind"]!="broadcast":
            continue
        ref=uid(part["refs"][0])
        delta=next(x for x in view.detail(ref)["changes"]
                   if x["collection"]=="workspace" and x["id"]==part["id"])
        item=delta["data"]["content"]
        broadcast.append(dict(ref=ref,kind=known(item["kind"],("belief","contradiction",
            "prediction_error","coverage_gap","observation","soma","association","library",
            "episode","relation","forecast","recap","recent","memory","goal","promise")),
            sources=[uid(x) for x in item["refs"][:8]]))
    return dict(request=uid(u["request"]),manifest=manifest,inputs=rows,broadcast=broadcast,
                semantic_use="unknown")


def jobs(view,ident):
    records=sorted((r for r in view.items("action").values() if not ident or r.data["id"]==ident),
                    key=lambda r:view.events[r.ref]["seq"],reverse=True)
    require(not ident or records,"missing_job")
    items=[]
    for rec in records[:48]:
        a=rec.data
        items.append(dict(id=uid(a["id"]),request=uid(a["request"]),thread=uid(a["thread"]),
            role=one(a["role"],ROLES),proposed=integer(a["proposed"]),started=nullable(a.get("started")),
            end=nullable(a.get("ended")),attempts=integer(a["attempts"]),state=known(a["state"],(
            "proposed","accepted","dispatching","running","cancelled","finished","rejected",
            "failed","unknown","reconciled")),pending=bool(a.get("pending")),
            rc=a.get("rc") if type(a.get("rc")) is int and 0<=a["rc"]<=255 else None,
            gate=counter(a.get("refusals",[]),REFUSALS),
            reason=known(a.get("reason"),(None,*REFUSALS)),
            receipt_count=len(a["effects"]),result_recorded=bool(a.get("result"))))
    return dict(total=len(records),limit=48,items=items)


def decision(view,u):
    for sid in reversed(view.order):
        b=view.events[sid]
        if b["kind"]=="compute.reserved" and b["grant"]==u["grant"]:
            body=view.detail(sid)
            facts=body["facts"]
            if facts["request"]!=u["request"]:
                continue
            a=facts["arbitration"]
            require(a["winner"]==u["thread"],"focus_mismatch")
            wait=integer(u["reserved_at"])-integer(a["queued"])
            focus=next(x["data"] for x in body["changes"] if x["collection"]=="focus")
            policy=focus["policy"]
            return dict(event=uid(sid),request=uid(u["request"]),winner=uid(a["winner"]),
                bounds={k:integer(policy[k]) for k in ("admitted","ready_gap","lease","urgent")},
                retain_focus=policy["retain_focus"] is True,
                cost_unit="occupied_ms_times_12_div_weight",
                reason=one(a["reason"],("interaction","fairness_due","focus_affinity",
                                        "lease_expired","service")),
                queued_ms=wait if wait>=0 else None,dispatch=integer(a["position"]),
                candidates=[dict(thread=uid(tid),queue=key,
                    missed=nullable(a["gap"].get(tid)),weighted_cost=nullable(a["cost"].get(tid)),
                    weight=nullable(a["weights"].get(tid)))
                    for key in ("urgent","admitted","waiting") for tid in a[key]][:64],
                candidate_count=sum(len(a[k]) for k in ("urgent","admitted","waiting")))
    require(False,"missing_arbitration")


def route(view,u):
    queue=decision(view,u)
    older=[s.data for s in view.items("unit").values()
           if s.data["session"]==u["session"] and s.data["seq"]<u["seq"]]
    if u["manifest"]["read_test"]:
        rule="migration_probe"
    elif older:
        rule="existing_binding"
    else:
        rule="session_binding"
        if u["provider"]=="deepseek" and u["role"]=="monolith" and view.get("runtime",u["grant"]):
            for sid in view.order:
                event=view.events[sid]
                if sid==queue["event"]:
                    break
                if event["kind"]!="focus.arbitration" or event["grant"]!=u["grant"]:
                    continue
                if any(c["collection"]=="runtime" and
                       c["data"].get("flash_exploration")==u["thread"]==c["data"]["subject"]
                       for c in view.detail(sid)["changes"]):
                    rule="paired_exploration"
                    break
    return dict(request=uid(u["request"]),thread=uid(u["thread"]),provider=one(u["provider"],PROVIDERS),
         mode=one(u["mode"],MODE),role=one(u["role"],ROLES),policy=digest(u["policy"]),
         session=uid(u["session"]),binding_reason=rule,prior_same_session=len(older),
         domains=[one(k,DOMAINS) for k in u["manifest"]["domains"]],auto_fallback=False,
         reserved_micro=nullable(u.get("held")),queue=queue)


def migrations(view,ident):
    results=[]
    for sid in reversed(view.order):
        event=view.events[sid]
        if not event["kind"].startswith("migration."):
            continue
        body=view.detail(sid)
        facts=body["facts"]
        tid=uid(facts["thread"])
        if ident and tid!=ident:
            continue
        change=next((x["data"] for x in body["changes"] if x["collection"]=="migration"),{})
        target=change.get("target",{})
        source=next((x.data["provider"] for x in view.items("unit").values()
                    if x.data["session"]==change.get("source")),facts.get("source"))
        reason=change.get("reason",facts.get("reason",facts.get("policy")))
        results.append(dict(thread=tid,event=uid(sid),time=integer(event["ingested"]),
            status=one(event["kind"].split(".")[1],("prepared","committed","aborted","degraded")),
            source=known(source,(*PROVIDERS,None)),target=known(target.get("provider"),(*PROVIDERS,None)),
            request=uid(change["request"]) if change.get("request") else None,
            revision=nullable(change.get("revision")),work_ref=uid(change["work_ref"]) if change else None,
            reason=known(reason,("explicit","ownership_loss","transfer_failed","continuity_loss",
                              "export_denied","dependencies_changed","correction_in_flight",None)),
            material=("summary_only" if change["abbreviated"] else "full_workset") if change else None,
            verified=bool(change.get("proof") and change.get("proof")==change.get("challenge")),
            provider_protocol_transferred=False))
        if len(results)==32:
            break
    return dict(events=results,limit=32)


def describe(view,operation,ident=None):
    """Only bounded typed fields. This view may also be used on a test-only Journal."""
    one(operation,VIEWS)
    if ident is not None:
        uid(ident)
    if operation=="replay":
        require(not ident,"unexpected_selector")
        return dict(digest=digest(view.checksum()),epoch=integer(view.epoch),cursor=integer(view.cursor),
                    events=len(view.events),threads=len(view.items("thread")),units=len(view.items("unit")),
                    actions=len(view.items("action")),replay_matches=True)
    if operation=="jobs":
        return jobs(view,ident)
    if operation=="threads":
        require(not ident,"unexpected_selector")
        items=sorted(view.items("thread"),key=lambda t:view.events[view.get("thread",t).ref]["seq"],
                     reverse=True)
        return dict(total=len(items),items=[describe_thread(view,tid,False) for tid in items[:64]],
                    limit=64)
    if operation=="inspect-thread":
        return describe_thread(view,last(view,"thread",ident).data["id"],True)
    if operation=="inspect-session":
        return session_info(view,ident)
    if operation=="migration-report":
        return migrations(view,ident)
    u=last(view,"unit",ident).data
    require("manifest" in u,"unsubmitted_unit")
    return {"inspect-unit":unit_info,"inspect-context":context,"explain-provider":route,"explain-focus":decision}[operation](view,u)
