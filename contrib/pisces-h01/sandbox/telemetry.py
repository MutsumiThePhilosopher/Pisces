"""Bounded figures from frozen Headlong records. Never emit text or identifiers."""
from __future__ import annotations

from pisces_h01.codec import Rejected, array, fields, flag, native_time, number, one, require

from pisces_h01.codex_rpc import RECORDED_EFFORTS as EFFORTS
from pisces_h01.limits import SHARED_METER_MS
from .archive_policy import EXTENDED
DURATIONS=("decision_ms","reply_ms","delivery_ms","ack_ms","remaining_ms")
COUNTS=("calls","in_tok","out_tok","think_tok","request_ms")
OUTCOMES=("delivered","failed","skipped","unconfirmed","simulated","no-reply")


def delta(start,end):
    if start is None or end is None:
        return None
    try:
        ms=native_time(end.get("ts"))-native_time(start.get("ts"))
        return ms if 0<=ms<=10800000 else None
    except Rejected:
        return None


def latency(steps,decision):
    """The delivery notice postdates Slack acceptance. It does not indicate a read."""
    first=next(s for s in steps if s["type"]=="message")
    marker,=[s for s in steps if s["type"]=="observation" and s.get("source")=="responder"
             and s.get("trigger_step")==first["step_id"] and
             s.get("decision") in ("replied","no-reply","reply-failed")]
    expected=decision if decision in ("no-reply","reply-failed") else "replied"
    require(marker["decision"]==expected,"reply_decision")
    message=next((s for s in steps if s.get("reply_to")==first["step_id"] and s["type"]=="message"),None)
    note=next((s for s in steps if s["type"]=="delivery"),None)
    finals=[s for s in steps if s["type"]=="final"]
    require((message is None)==(note is None)==(decision in ("no-reply","reply-failed")),"delivery_timing")
    return dict(result=decision,decision_ms=delta(first,marker),reply_ms=delta(first,message),
                delivery_ms=delta(message,note),ack_ms=delta(first,note) if decision=="delivered" else None,
                remaining_ms=delta(note,steps[-1]),
                before_final=steps.index(note)<steps.index(finals[-1]) if note and finals else None)


def total(rows,key,limit=10**7):
    # Missing telemetry is not a zero measurement. Disallow partial totals.
    if not rows or any(r.get(key) is None for r in rows):
        return None
    return sum(number(r[key],0,limit,integer=True) for r in rows)


def usage(rows, *, shared=False,window=None):
    require(not any(r.get("estimated",False) for r in rows),"estimated_usage")
    efforts=[one(r["h01_effort"],EFFORTS) if "h01_effort" in r else None for r in rows]
    max_ms = SHARED_METER_MS if shared else 270000
    if shared and window and "seconds_left" in window:
        max_ms = number(window["seconds_left"],130,10800,integer=True)*1000
    return dict(calls=len(rows),in_tok=total(rows,"in_tok"),out_tok=total(rows,"out_tok"),
                think_tok=total(rows,"think_tok"),efforts=efforts,
                request_ms=total(rows,"h01_request_ms",max_ms))


def measure(rec,steps,rows,runs):
    primary=[r for r in rows if r.get("run_id") in runs]
    other=[r for r in rows if r.get("run_id") not in runs]
    turns=[s for s in steps if s["type"] in ("reasoning","final") and
           s.get("run_id") in runs and "llm_s" in s]
    outputs=[s for s in steps if s["type"]=="shell-output" and s.get("run_id") in runs]
    native=usage(primary, shared=rec["state"]=="follow" and "session" in rec,window=rec.get("session"))
    # Retain the only historical evidence for initial, single-wake runs.
    if rec.get("efforts") and len(rec["efforts"])==len(primary):
        if native["efforts"]==[None]*len(primary):
            native["efforts"]=list(rec["efforts"])
        else:
            require(native["efforts"]==rec["efforts"],"effort_mismatch")
    dm=rec["state"]=="dialog" and "slack" in rec
    result=dict(checkpoint=rec["checkpoint"],kind=rec["state"],native=native,
                auxiliary=usage(other),unmetered=rec.get("unmetered",0),
                llm_s=total(turns,"llm_s",10800) if len(turns)==len(primary) else None,
                exec_s=total(outputs,"exec_s",10800),
                latency=latency(steps,rec["slack"]) if dm else None)
    if "inline" in rec:
        result["inline"]=rec["inline"]
    return result


def checked(rows,records):
    """Revalidate in the operator, binding each row to a committed receipt."""
    for i,(row,rec) in enumerate(zip(array(rows,len(records),len(records)),records),1):
        fields(row,("checkpoint","kind","native","auxiliary","unmetered","llm_s","exec_s","latency"),
               ("inline",) if "inline" in rec else ())
        if rec["state"]=="continuity":
            require(row==rec["measure"],"mixed_measurement")
        if "inline" in rec:
            from .inline import validate
            require(rec["state"]=="follow" and "session" in rec and row.get("inline")==rec["inline"],
                    "inline_metrics")
            validate(row["inline"],rec["real"],rec["reserved"])
        require(number(row["checkpoint"],1,EXTENDED,integer=True)==i==rec["checkpoint"]
                and row["kind"]==rec["state"] and
                number(row["unmetered"],0,1,integer=True)==rec.get("unmetered",0),"metrics_binding")
        for item in (row["native"],row["auxiliary"]):
            fields(item,(*COUNTS,"efforts"))
            n=number(item["calls"],0,180,integer=True)
            for k in COUNTS[1:]:
                if item[k] is None:
                    require(not n or k in ("think_tok","request_ms"),"missing_usage")
                else:
                    require(n,"orphan_usage")
                    shared = item is row["native"] and rec["state"]=="follow" and "session" in rec
                    bound = SHARED_METER_MS if shared else 270000
                    if shared and "seconds_left" in rec["session"] and k=="request_ms":
                        bound = number(rec["session"]["seconds_left"],130,10800,integer=True)*1000
                        require(item[k]<=bound,"window_usage")
                    number(item[k],0,n*(bound if k=="request_ms" else 10**7),integer=True)
            for label in array(item["efforts"],n,n):
                if label is not None:
                    one(label,EFFORTS)
        for k in ("calls","in_tok","out_tok"):
            a,b=row["native"][k],row["auxiliary"][k]
            require((a or 0)+(b or 0)==(rec["reserved"]-row["unmetered"] if k=="calls" else rec[k]),
                    "usage_binding")
        for k in ("llm_s","exec_s"):
            if row[k] is not None:
                number(row[k],0,180*10800,integer=True)
        info=row["latency"]
        if rec["state"]!="dialog" or "slack" not in rec:
            require(info is None,"unexpected_latency")
            continue
        fields(info,("result","before_final",*DURATIONS))
        require(one(info["result"],OUTCOMES)==rec["slack"],"post_binding")
        for k in DURATIONS:
            if info[k] is not None:
                number(info[k],0,10800000,integer=True)
        if info["before_final"] is not None:
            flag(info["before_final"])
        if info["result"]!="delivered":
            require(info["ack_ms"] is None,"false_ack")
        if info["result"]=="no-reply":
            require(all(info[k] is None for k in ("reply_ms","delivery_ms","remaining_ms","before_final")),
                    "false_reply")
        if all(info[k] is not None for k in ("ack_ms","reply_ms","delivery_ms")):
            require(info["ack_ms"]==info["reply_ms"]+info["delivery_ms"],"latency_order")
    return rows
