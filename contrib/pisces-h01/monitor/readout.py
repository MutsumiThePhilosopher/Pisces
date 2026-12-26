"""Owner-only, one-way view of receipts. The HTTP process never gets a slot or log path."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import unicodedata

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent if (HERE.parent/"sandbox").is_dir() else Path("/run/eye/runtime/contrib/pisces-h01")
sys.path.insert(0, str(SOURCE))
sys.path.append(str(HERE))
sys.dont_write_bytecode = True
from autonomy_panel import mounted_snapshot
from pisces_h01 import adapter, limits, native_model
from pisces_h01.codec import canonical, hashed, native_time, number, ordinary_words, parse, public_data, require, uid
from sandbox import connected, focus, inline, interval, night_review, telemetry, vault

CAP = 1024 * 1024
KINDS = ("thought", "action", "observation", "final", "book", "web")
STATES = ("supported","refuted","contested","unknown")
VERDICTS = ("verified","contradicted","expired_unobserved","inapplicable","cancelled","invalid")
SIGNS = ("h01.belief.revised", "h01.prediction.resolved", "h01.attention.presented",
         "h01.web.requested", "h01.web.received")
SENSITIVE = re.compile(
    r"(?i)(?:\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|"
    r"密码|口令|验证码|私钥|密码重置|订阅链接|访问令牌|授权码|密钥|"
    r"(?<!\w)(?:authorization|password|passphrase|secret|set-cookie|cookie|api[_-]?key|"
    r"otp|bearer|access[_-]?token|refresh[_-]?token|session[_-]?id|credential|token)\b)")
PRIVATE = re.compile(r"(?i)(?:[a-z0-9+/_-]{36,}|https?://|www\.|(?<!\d)\d{9,}(?!\d))")
URL = re.compile(r"(?i)(?:https?://|www\.)\S+")
REFERENCE = re.compile(r"(?i)(?<![a-z0-9+/_-])(?:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-"
                       r"[0-9a-f]{12}|[0-9a-f]{64})(?![a-z0-9+/_-])")


def count(n, maximum=2**45):
    return number(n, 0, maximum, integer=True)


def known(value, choices, default=None):
    return value if type(value) is str and value in choices else default


# Public cards still use the original strict policy. This separate renderer
# operates only on the device-bound, complete owner projection. Never persist
# an unexamined fragment of a partial credential.
MASKS=("format","size","identifier","credential","control","link","unclassified","legacy")
OWNER_BYTES=256*1024


def owner_text(value,*,large=False):
    if not isinstance(value,str) or not value.strip():
        return "",None
    if (len(value)>(OWNER_BYTES if large else 65536) or
            len(value.encode("utf-8","replace"))>(OWNER_BYTES if large else 60000)):
        return "","size"
    text=unicodedata.normalize("NFKC",value)
    if any(unicodedata.category(c) in ("Cc","Cf","Cs") and c not in "\n\r\t" for c in text):
        return "","control"
    try:
        public_data(text)
    except (ValueError,TypeError,UnicodeError,RuntimeError):
        return "","credential"
    # Check for a numeric token *count* followed by punctuation or a unit.
    # A bare label, assignment, authentication header or key remains blocked.
    safe=re.sub(r"(?i)(?<=\d)([ \t]*)token\b(?=$|[ \t]*(?:[，。、,.!?！？)）]|左右|以内|以上|以下|上限|预算))",
                r"\1词元",text)
    if SENSITIVE.search(ordinary_words(safe)):
        return "","credential"
    checked=filtered(value,large=large)
    if checked:
        return checked,None if checked==value.strip() else "link" if URL.search(value) else "identifier"
    # Keep the provider's original characters. A count is not a credential.
    plain=REFERENCE.sub("〔标识已隐藏〕",URL.sub("〔链接已隐藏〕",value.strip()))
    if not REFERENCE.sub("",URL.sub("",value)).strip():
        return "","link" if URL.search(value) else "identifier"
    masked=PRIVATE.sub("〔长编号已隐藏〕",plain)
    compare=unicodedata.normalize("NFKC",masked)
    if PRIVATE.search(compare):
        return "","identifier"
    if masked!=plain and not PRIVATE.sub("",plain).strip():
        return "","identifier"
    try:
        public_data(compare)
    except (ValueError,TypeError,UnicodeError,RuntimeError):
        return "","credential"
    return masked,("identifier" if masked!=value.strip() else None)


def filtered(value,*,large=False):
    # Only explicit, user-requested artifacts. No raw commands, hidden thought
    # fields, arbitrary stdout, queries, links, local files or chat messages.
    if not isinstance(value, str) or not value.strip() or len(value) > (OWNER_BYTES if large else 65536):
        return None
    try:
        text = unicodedata.normalize("NFKC", value)
        public_data(text)
        if SENSITIVE.search(text):
            return None
        if any(unicodedata.category(c) in ("Cc", "Cf", "Cs") and c not in "\n\r\t" for c in value):
            return None
        # Check the intact record before removing references. Never keep a
        # truncated URL, even when a link crosses the visible budget boundary.
        value = value.strip()
        plain = REFERENCE.sub("〔标识已隐藏〕",URL.sub("〔链接已隐藏〕",value))
        norm = unicodedata.normalize("NFKC", plain)
        public_data(norm)
        if (SENSITIVE.search(norm) or PRIVATE.search(norm) or
                not REFERENCE.sub("",URL.sub("",value)).strip()):
            return None
        return plain
    except (ValueError, TypeError, UnicodeError, RuntimeError):
        return None


def excerpt(value, limit=1800):
    text = filtered(value)
    return text[:limit] if text else None


def fit(items, budget):
    """Bound a card while keeping the most recent available note of each kind."""
    if not items:
        return []
    keep = set({x["kind"]:i for i,x in enumerate(items)}.values())
    for i in reversed(range(len(items))):
        if len(keep)>=15:
            break
        keep.add(i)
    lengths = {i:0 for i in sorted(keep)}
    # Share space first. Spend any surplus on authored records before echoes.
    for i in lengths:
        n = min(budget//len(keep), len(items[i]["text"]))
        lengths[i] = n
    left = budget-sum(lengths.values())
    for i in sorted(lengths,key=lambda i:(items[i]["kind"] in ("book","web"),-i)):
        extra = min(left,len(items[i]["text"])-lengths[i])
        left -= extra
        lengths[i] += extra
    return [dict(items[i],text=items[i]["text"][:n],cut=items[i]["cut"] or n<len(items[i]["text"]))
            for i,n in lengths.items() if n]


def page_line(line, observed):
    if not line.startswith("{") or len(line) > 32000:
        return
    try:
        x = json.loads(line)
        if not isinstance(x, dict) or x.get("untrusted") is not True or type(x.get("page")) is not int:
            return
        p = count(x["page"], 100000)
        if p < 1:
            return
        if set(x) == {"page","pages","text","untrusted"} and p <= count(x["pages"], 100000):
            return "book", x["text"], p
        if x.get("status") == "ok" and isinstance(x.get("receipt"),str):
            rid = x.pop("receipt")
            x.pop("web_reads_left",None)
            x.pop("block_reads_left",None)
            if (observed.get(rid)==hashed(x) and set(x)=={"page","status","untrusted","text",
                                                           "title","url","links","more","truncated"}):
                observed.pop(rid)
                return "web", x["text"], p
    except (ValueError, TypeError, UnicodeError, RuntimeError, RecursionError):
        return


def products(steps, limit=5800):
    runs = {s["step_id"] for s in steps if s.get("type") == "shellm-run"}
    require(len(runs) == 1, "multiple_runs")
    rows, signals, changes, observed = [], {}, [], {}
    withheld = False

    def note(kind, text, page=None, stamp=None):
        nonlocal withheld
        n = 900 if page else 2400
        value,_ = owner_text(text)
        if not value:
            withheld = True
            return
        at = native_time(stamp)//1000 if stamp is not None else None
        rows.append(dict(kind=kind, text=value[:n], page=page, at=at, cut=len(value)>n,
                         masked=value!=text.strip()))
        # Bound transient storage independently of the number of stdout lines.
        if len(rows)>36:
            rows[:] = fit(rows,36*2400)
            withheld = True

    for s in steps:
        kind = s.get("type")
        if kind == "h01" and s.get("kind") in SIGNS:
            k = s["kind"].split(".", 1)[-1]
            signals[k] = signals.get(k, 0)+1
            payload = s.get("payload",{})
            if (k=="web.received" and s.get("producer")=="observer" and s.get("mode")=="actual"
                    and payload.get("status")=="ok"):
                observed[s["step_id"]] = payload["digest"]
            if k=="belief.revised":
                for delta in payload.get("changes",[])[:8]:
                    before = known(delta.get("before"),STATES,"new")
                    after = known(delta.get("after"),STATES)
                    if after and before!=after and len(changes)<16:
                        changes.append([before,after])
            if k=="prediction.resolved" and known(payload.get("status"),VERDICTS) and len(changes)<16:
                changes.append(["forecast",payload["status"]])
        if s.get("run_id") not in runs:
            continue
        if (kind in ("thought", "action", "observation") and s.get("source") == "monolith") or kind == "final":
            note(kind, s.get("content"), stamp=s.get("ts"))
        elif kind == "shell-output" and isinstance(s.get("stdout"), str):
            for line in s["stdout"][:64000].splitlines()[:80]:
                item = page_line(line, observed)
                # A generic provider-tool stdout can imitate a book JSON
                # document. Web material still requires its independent receipt.
                if item and (not s.get("tool") or item[0]=="web"):
                    note(*item, stamp=s.get("ts"))
    chosen = fit(rows,limit)
    return dict(notes=chosen, signals=signals, changes=changes, withheld=withheld or len(rows)>len(chosen))


def samples(steps, ledger):
    """Extract only numeric usage and enumerated labels. Never return prompt or response fields."""
    runs={s["step_id"] for s in steps if s["type"]=="shellm-run"}
    return [dict(group="native" if e.get("run_id") in runs else "auxiliary",
                 effort=known(e.get("h01_effort"),telemetry.EFFORTS),
                 in_tok=e["in_tok"],out_tok=e["out_tok"],think_tok=e.get("think_tok"),
                 request_ms=e.get("h01_request_ms")) for e in ledger]


def check_samples(values, row):
    require(type(values) is list and len(values)<=180, "meter_size")
    result=[]
    for e in values:
        group=known(e["group"],("native","auxiliary"))
        require(group,"meter_group")
        t=e["think_tok"]
        result.append(dict(group=group, effort=known(e.get("effort"),telemetry.EFFORTS),
                           in_tok=count(e["in_tok"],10**7),out_tok=count(e["out_tok"],10**7),
                           think_tok=count(t,10**7) if t is not None else None,
                           request_ms=duration(e,"request_ms")))
    for group in ("native","auxiliary"):
        matching=[e for e in result if e["group"]==group]
        require(len(matching)==row[group]["calls"],"meter_count")
        for k in ("in_tok","out_tok","think_tok","request_ms"):
            total=telemetry.total(matching,k,limits.WINDOW_SECONDS*1000)
            require(total==row[group][k],"meter_total")
    return result


def sealed(records, previous):
    """Run only in the networkless, dropped-UID read-only view."""
    folder = Path("/run/eye/records")
    require(os.getuid() == os.geteuid() == 65534 and not os.getgroups() and
            {n for _,n in socket.if_nameindex()} <= {"lo"} and
            os.statvfs(folder).f_flag & os.ST_RDONLY, "isolation")
    meters = night_review.reconcile(folder, records, measured=True)["measurements"]
    # Check each immutable generation prefix in reconcile. Extract only the
    # matching suffix of a private Monolith wake. Never export dialog content.
    past = spent = 0
    cards, calls = {}, {}
    prior=max((r["checkpoint"] for r in records[:previous] if "session" in r),default=0)
    for rec in records:
        from sandbox.archive_policy import EXTENDED
        idx = count(rec["checkpoint"], EXTENDED)
        identity = folder/f"v{idx}"/"ids/pisces"
        header = night_review.checked_file(identity/"info.txt", 16384).decode()
        root = uid(dict(line.split("=",1) for line in header.splitlines())["root_trajectory"])
        log,_ = adapter.find_log(identity/"trajectories",root)
        data = night_review.checked_file(log)
        path=identity/"usage/llm.jsonl"
        ledger=night_review.checked_file(path) if os.path.lexists(path) else b""
        if idx>previous or idx==prior:
            steps=[parse(line,adapter.LINE_MAX) for line in data[past:].splitlines()]
            if rec["state"] == "follow" and "session" in rec:
                cards[str(idx)] = products(steps, min(5800,175000//max(1,len(records)-previous+1)))
            if idx>previous:
                calls[str(idx)]=samples(steps,[parse(line,65536) for line in ledger[spent:].splitlines()])
        past = len(data)
        spent = len(ledger)
    print(canonical(dict(meters=meters, cards=cards, calls=calls)))


def recheck(card):
    safe = []
    for e in card["notes"][:15]:
        kind = known(e["kind"], KINDS)
        page = count(e["page"],100000) if kind in ("book","web") else None
        t,_ = owner_text(e["text"])
        t=t[:2400]
        if t and kind:
            at=count(e["at"],253402300799) if e.get("at") is not None else None
            safe.append(dict(kind=kind, page=page, at=at, text=t, cut=e.get("cut") is True,
                             masked=e.get("masked") is True or t!=e["text"].strip()))
    return dict(notes=safe, withheld=card.get("withheld") is True or len(safe) != len(card["notes"]),
                changes=[[a,b] for a,b in card["changes"][:16]
                         if a in (*STATES,"new") and b in STATES or a=="forecast" and b in VERDICTS],
                signals={k: count(v,10000) for k,v in card["signals"].items() if "h01."+k in SIGNS})


def details(slot, end, previous):
    base,_ = vault.layout(slot)
    folder = base.with_name(base.name+".interval")
    state = interval.state(folder)
    rs = [interval.read(folder, p.name) for p in sorted(folder.glob("pulse-*.json"))]
    rs = [x for x in rs if x["state"] in ("partial","completed")]
    rs += night_review.continuations(base,state,night_review.closed_marker(folder).is_file())
    require(len(rs) >= end and 1 <= end <= vault.classic_limit(base), "incomplete")
    rs = rs[:end]
    # The reader receives trusted control receipts, never a request from a browser.
    result = subprocess.run(["/usr/bin/python3","-ISB",str(HERE/"readout.py"),"--sealed"],
                            input=canonical([rs,previous]).encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            timeout=35, user=65534, group=65534, extra_groups=(), cwd="/",
                            env=dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC"))
    require(result.returncode == 0, "reader")
    bundle = json.loads(result.stdout)
    require(len(result.stdout) < CAP, "view_size")
    rows = telemetry.checked(bundle["meters"], rs)
    index = {}
    for rec,row in zip(rs,rows,strict=True):
        i = row["checkpoint"]
        latency = row["latency"] or {}
        data = {k: latency.get(k) for k in telemetry.DURATIONS}
        for label in ("native","auxiliary"):
            sample = row[label]
            data[label] = dict(sample)
        if i>previous:
            data["samples"]=check_samples(bundle["calls"][str(i)],row)
        if rec["state"] == "follow" and "session" in rec and str(i) in bundle["cards"]:
            data.update(recheck(bundle["cards"][str(i)]))
        if rec["state"] == "follow" and "session" in rec and i>previous:
            require("notes" in data,"missing_card")
        index[i] = data
    return index


def live_work(base, s, end):
    if not s["active"] or s.get("closed"):
        return None
    location = base/f'period-{s["previous"]:02}'
    if "private_dm" in s and not s.get("direct"):
        location /= "connected"
    if s.get("priority") and not s.get("direct"):
        location /= "priority"
    if s.get("resumptions"):
        location /= f'resume-{count(s["resumptions"],48):02}'
    claims = [(f'input-{end+1:02}',"dialog"), (f'begin-{count(s["completed"])+1:02}',"wake")]
    for name,kind in claims:
        if (location/name).is_file():
            begin = interval.read(location,name)
            stamp = count(begin["start"])
            prior = (count(begin["previous"]) if kind == "dialog"
                     else s["requests"]-count(begin["session"]["requests_left"]))
            require(0 <= prior <= s["reserved"], "claim_count")
            times = []
            for j in range(prior+1, count(s["reserved"],180)+1):
                item = interval.read(location,f"call-{j:03}")
                require(item.get("dialog")==end+1 if kind=="dialog"
                        else item.get("round")==s["completed"]+1, "claim")
                when = count(item["at"])
                require(stamp <= when < s["until"], "claim_time")
                times.append(when)
            return dict(kind=kind,start=stamp,times=times)
    return None


def duration(item, name):
    t = item.get(name)
    return count(t, limits.WINDOW_SECONDS*1000) if t is not None else None


def during(e):
    return dict(index=count(e["index"],179), calls=count(e["calls"],native_model.CALLS),
                presented=e["presented"] is True, result=known(e["decision"],inline.OUTCOMES),
                queue_ms=duration(e,"queue_ms"), compose_ms=duration(e,"compose_ms"),
                delivery_ms=duration(e,"delivery_ms"))


def activity(row,extra):
    out = {k: count(row[k]) for k in ("checkpoint","start","finished","calls","in_tok","out_tok")}
    if "decision" in row:
        delay = row.get("queue_ms")
        out.update(kind="dialog", queue_ms=count(delay) if delay is not None else None,
                   result=known(row["decision"],telemetry.OUTCOMES))
    else:
        b = row.get("boundary") or {}
        a = row["activities"]
        out.update(kind="wake", num=count(row["round"]), complete=row["complete"] is True,
                   unmetered=count(row.get("unmetered",0),1),
                   web=count(row["web"]), web_ok=count(row["web_ok"]), bad=count(row["bad_exits"]),
                   result=known(b.get("reason"),("voluntary_final","final_at_limit","final_with_error",
                       "call_limit_without_final","native_error","no_final","provider_network",
                       "provider_worker_timeout","provider_output_limit","provider_idle_timeout",
                       "provider_window_deadline","window_margin","operator_pause","operator_stop")),
                   embedded=[during(e) for e in row.get("inline",[])],
                   cap=count(b["max_output"]) if "max_output" in b else None,
                   wait=count(b["worker_seconds"]) if "worker_seconds" in b else None,
                   idle_clock="window_ms" in b, elapsed_ms=duration(b,"elapsed_ms"),
                   quiet_ms=duration(b,"quiet_ms"),
                   signals_seen=count(b["progress_events"]) if "progress_events" in b else None,
                   activities={k:count(a[k]) for k in ("action","thought","idle","observation",
                                                       "shell-output","h01.request","final")})
    out.update(extra.get(row["checkpoint"], {}))
    return out


REASONS = ("requests","time_margin","deadline","capacity","rounds","offline",
           "operator_stop","operator_pause","incomplete","interrupted","failed")
POLLS = (*inline.OUTCOMES, "no-new-message", "slack_busy", "slack_disabled",
         "slack_unconfirmed", "slack_ratelimited", "cooldown", "history_gap")


def build(s, now, work, extra, capacity=vault.WAKE_CHECKPOINTS):
    rows = sorted(s.get("rounds", [])+s.get("dialogs", []), key=lambda r:r["checkpoint"])
    last = s.get("last")
    since = count(last["finished"]) if last else count(s.get("discarded_end",0) or 0)
    due = since + count(s["rest_seconds"]) if since else s["start"]
    dm = s.get("private_dm") or {}
    poll = dm.get("last") or {}
    last_poll = poll.get("finished")
    active = bool(s["active"] and not s["closed"] and now < s["until"])
    left, calls = s["until"]-now, s["requests"]-s["reserved"]
    eligible = (active and dm and left >= connected.DM_MARGIN and
                calls >= native_model.CALLS and len(rows)+s["previous"]<capacity)
    # The release doesn't record the applied idle policy in a fresh grant.
    # Use the most conservative admission margin until there is a receipt.
    boundary = (last or {}).get("boundary",{})
    seconds = boundary.get("worker_seconds",limits.SHARED_SECONDS)
    admission = limits.admission(seconds)
    gap_ok = (eligible and work and work["kind"]=="wake" and s.get("priority")
              and calls >= inline.MIN_CALLS and left >= max(inline.MIN_SECONDS,admission+30))
    safe_wake = (active and not work and not s["pending"] and calls and
                 s["attempted"] < s["limit"] and s["previous"]+len(rows)<capacity
                 and max(now,due)+max(focus.MINIMUM,admission+50) <= s["until"])
    status = ("review" if s["issue"] or (s["pending"] and not active) else
              "stopped" if not active else work["kind"] if work else
              "saving" if s["pending"] else "rest" if now < due else
              "ready" if safe_wake else "listening" if eligible else "ending")
    d = {k: count(s[k]) for k in ("start","until","completed","requests","reserved","limit","rest_seconds")}
    d.update(now=now,active=active,real=s["real"] is True,status=status,
             stop=known((s.get("closed") or {}).get("reason"),REASONS),
             interrupted=known(((s.get("issue") or {}).get("controller") or {}).get("category"),
                               ("missing_receipt",)),
             ended=count(s["closed"]["ended"]) if s.get("closed") else None,
             lost=count(s.get("abandoned",0)),work=work,
             due=due if safe_wake else None,
             messages={k:count(dm.get(k,0)) for k in ("received","delivered","failed","no-reply",
                                                       "unconfirmed","skipped","polls","interval_s",
                                                       "inline","presented","reply-failed")},
             linked=bool(dm),eligible=bool(eligible),between=bool(gap_ok),
             poll_result=known(poll.get("decision"),POLLS),
             last_poll=count(last_poll) if last_poll is not None else None,
             rows=[activity(item,extra) for item in rows])
    return d


def action_summary(items):
    """Only fixed capability labels and bounded exit codes may reach the dashboard."""
    allowed=("staged_local","sandbox_job","memory_read","world_query","local")
    out=[]
    require(type(items) is list and len(items)<=32,"tool_count")
    for kind,rc in items:
        require(kind in allowed and (rc is None or type(rc) is int and -255<=rc<=255),"action")
        out.append([kind,rc])
    return out


def publication_refusals(record):
    """No filenames, stderr or worker output. A nonzero exit code alone proves nothing."""
    categories={"protected_name":"protected","protected_file":"protected","stage_link":"protected",
                "deletion_denied":"delete","sensitive":"screened","file_conflict":"changed",
                "file_readset_changed":"changed","stage_size":"capacity","stage_entries":"capacity",
                "stage_quota":"capacity","changes_limit":"capacity","stage_type":"shape","stage_name":"shape"}
    notes=record.get("refusals")
    if not notes:
        return []
    binding={k:record[k] for k in ("grant","request","receipt","actions","proof")}
    if (type(notes) is not list or len(notes)>len(record["actions"])
            or record.get("refusal_proof")!=hashed([binding,notes])):
        return []
    out={}
    for note in notes:
        if type(note) is not list or len(note)!=2:
            return []
        n,kind=note
        if not (type(n) is int and 0<=n<len(record["actions"]) and n not in out
                and record["actions"][n]==["sandbox_job",125] and type(kind) is str and kind in categories):
            return []
        out[n]=categories[kind]
    return sorted(out.items())


def entry_key(grant,n,request):
    return hashed(["owner-entry/1",grant,n,request])


# Bound both snapshot size and the amount of data ever sent over the one-way socket.
HISTORY = 4


def funded_boundary(folder,auth,info,g,older,seal):
    """A new budget starts a fresh view. Only a continuation inherits earlier calls."""
    from sandbox import managed_period as owner,period_epoch as epoch,period_span as span,period_crossed,period_late
    from sandbox import period_refresh as refresh,period_terminal
    obj=auth["terms"]
    carry=info["carry"]
    old=older["carry"]
    epoch.check_agency(obj,carry,g)
    first=carry["block"]==1
    new=obj["schema"]==epoch.NEW
    funding=obj["funding"]
    reviewed=not new and "reviewed" in obj
    crossing=(reviewed and first and not seal["ok"] and
              (epoch.public_read.parent_seal(seal) if obj["schema"]==epoch.public_read.SCHEMA else
               seal["reason"]==(epoch.resume.PHASE if obj["schema"]==epoch.resume.SCHEMA else "segment_failed")))
    renewed=obj["schema"]==refresh.SCHEMA
    policy=epoch.clock_policy(obj)
    timed=bool(policy)
    require(refresh.fee(obj)==carry.get("study_debit",0),"study_carry")
    recap=policy is epoch.cadence and obj["allow"]==epoch.cadence.tail.ALLOW
    late=not new and (obj["allow"]==period_late.FOLLOW or renewed or recap)
    if first and recap:
        require(seal.get("prior_phase")==epoch.cadence.tail.PHASE,"recap_parent")
    if late:
        require(epoch.continuation(obj,period_late.PHASE) and not reviewed and "terminal" not in auth
                and "crossing" not in auth and (not first or not seal["ok"] and
                seal["reason"]==period_late.PHASE and seal["recovered"]),"feedback_parent")
    expected=(epoch.ALLOW if new else refresh.ALLOW if renewed else period_late.FOLLOW if late else epoch.RAISE_OUTPUT if obj["schema"]==epoch.RESIZE
              else period_crossed.ALLOW if reviewed else epoch.FOLLOW)
    if "terminal" in auth:
        require(not new and reviewed and "crossing" not in auth and
                obj.get("reviewed")==hashed(auth["terminal"]) and period_terminal.matches(obj,auth["terminal"]),
                "terminal_parent")
        expected=policy.ALLOW if timed else period_terminal.RESIZE if obj["schema"]==epoch.RESIZE else period_terminal.ALLOW
    sharing=policy in (epoch.sharing,epoch.cadence)
    if epoch.resume.public_hold(obj):
        require("terminal" in auth and crossing == first, "recap_hold")
        approval=epoch.resume.review.for_terms(obj)
        if approval in (epoch.resume.review.NOTES, epoch.resume.review.JOIN):
            require(carry.get("isolated_tokens")== (approval.prior_holds+1)*span.TERRA_HOLD,
                    "notes_hold")
        expected=(epoch.resume.review.JOIN_ALLOW if approval is epoch.resume.review.JOIN
                  else epoch.resume.review.NOTES_ALLOW if approval is epoch.resume.review.NOTES
                  else epoch.resume.review.ALLOW if approval else epoch.resume.RECAP)
    if policy is epoch.public_read:
        require("terminal" in auth and crossing==first and
                carry.get("isolated_tokens")==epoch.public_read.APPROVED.prior_holds*span.TERRA_HOLD,
                "read_parent")
    if policy in (epoch.cadence,epoch.public_read) or epoch.resume.public_hold(obj):
        require(g.rest_ms==0,"round_cadence")
        epoch.cadence.match(obj,g)
    if sharing:
        require(not reviewed and "terminal" not in auth and "crossing" not in auth,
                "initiative_parent")
        if policy is epoch.cadence and obj["allow"]==epoch.cadence.READ:
            expected=epoch.cadence.READ
        else:
            expected=epoch.cadence.tail.ALLOW if recap else policy.ALLOW
    if timed:
        require((sharing or "terminal" in auth) and policy.window(obj,auth["started"])
                and funding["issued"]<=carry["origin"]<=auth["started"]
                and carry["inbox_start"]==period_terminal.inbox_boundary(policy,obj,auth["started"],info["start"]),
                "timeout_boundary")
    require((crossing or first and late or seal["ok"]) and obj["allow"]==expected
            and obj.get("owl")==carry.get("owl") and g.managed_image==("owl" in obj)
            and g.backends["codex"].target==span.terra_target(obj)
            and g.backends["codex"].verified_window_tokens==span.terra_bound(obj)
            and g.backends["deepseek"].target==span.requested_window(obj)
            and g.backends["deepseek"].max_output==obj["flash_output"]
            and g.receive==g.backends["codex"].max_output==obj["max_output"]
            and (timed or funding["issued"]<=carry["inbox_start"]==carry["origin"]<=auth["started"])
            and all(carry[k]==obj[k] for k in ("material","export","target","study"))
            and (timed or obj["until"]<=funding["issued"]+span.MAXIMUM),"epoch_scope")
    if first:
        require(old["span"]==obj["predecessor_span"] and
                g.terra_spent==obj["terra_spent"] and g.flash_paid_micro==obj["paid_micro_cny"]
                and g.initiative_limit==obj["initiatives"],"epoch_predecessor")
        if new:
            require(funding["id"]==obj["id"] and funding["anchor"]==obj["previous"]
                    and old["until"]<=funding["issued"] and carry["origin"]==auth["started"]
                    and epoch.metered(obj,span.Meter()),"epoch_boundary")
            return True
        previous=folder.parent/("span-"+uid(old["span"]))
        require(not previous.is_symlink() and (late or (crossing if reviewed else seal["reason"]=="drain")),"epoch_parent")
        parent=owner.read(previous/"authority")
        terms=parent["terms"]
        require(terms["schema"] in epoch.SCHEMAS and terms["id"]==old["span"]
                and parent["stamp"]==hashed(terms)==old["authority"]
                and obj.get("owl")==terms.get("owl") and epoch.same_scope(obj,terms)
                and old["until"]==terms["until"]
                and refresh.inherited(obj,terms,auth["started"]),"epoch_continuation")
    require((timed or old["inbox_start"]==carry["inbox_start"])
            and (first and (renewed or timed) or old["until"]==carry["until"])
            and old.get("owl")==carry.get("owl") and old["target"]==carry["target"],"epoch_inbox")
    return False


def prior_periods(current):
    """Verify immutable predecessors, including shortened or extended blocks of one span."""
    from sandbox import managed_period as owner,period_status
    from sandbox.period_span import (SCHEMA,SUCCESSOR,FOLLOW,REVIEW,RESUME,
                                     OBSERVE,SUPERVISED,window_scope)
    from sandbox.period_review import linked
    from sandbox import period_window,period_queue,period_epoch,period_crossed,period_late
    path,info,g=current
    for _ in range(HISTORY):
        carry=info.get("carry")
        if not carry or "previous" not in carry:
            return
        ident=uid(carry["previous"])
        prev=path.parent/("v2-"+ident)
        require(not prev.is_symlink() and prev!=path,"predecessor")
        older,frame=owner.receipts(prev)
        seal=owner.read(prev/"sealed")
        prior=period_status.Grant.load(older["authority"])
        require(prior.id==ident and prior.purpose==g.purpose and
                all(older[k]==info[k] for k in ("root","original_guard","instance")) and
                older["previous"]+1==info["previous"]==seal["generation"] and
                seal["root"]==info["root"] and
                info["previous_digest"]==seal["digest"]==frame["digest"] and
                (seal["ok"] or seal["reason"]==period_late.PHASE and
                    period_late.linked(prev,older,frame,seal,info) or
                    (period_window.linked if frame["mail"]["fault"] else
                    period_crossed.linked if prior.managed_image else linked)(prev,older,frame,seal,info)) and
                seal["replay_matches"] and seal["stopped"] and
                (not any(seal["pending"].values()) or not seal["ok"] and prior.managed_image
                 and (seal["reason"]==period_epoch.resume.PHASE and seal["pending"]==period_epoch.resume.PENDING
                      or period_epoch.public_read.parent_seal(seal)))
                and not frame["mail"]["unknown"] and
                older["start"]<=info["start"]<info["end"],"predecessor")
        if "span" in carry:
            folder=path.parent/("span-"+uid(carry["span"]))
            require(not folder.is_symlink(),"span_path")
            auth=owner.read(folder/"authority")
            obj=auth["terms"]
            block=count(carry["block"],96)
            boundary=obj["schema"] in period_epoch.SCHEMAS and funded_boundary(folder,auth,info,g,older,seal)
            if obj["schema"]==OBSERVE:
                require(obj["allow"]==SUPERVISED and seal["ok"] and
                        carry["inbox_start"]==older["carry"]["inbox_start"] and
                        g.backends["deepseek"].max_output==obj["flash_output"],"observation_history")
                if block==1:
                    previous=path.parent/("span-"+uid(obj["predecessor_span"]))
                    require(not previous.is_symlink() and older["carry"]["span"]==obj["predecessor_span"]
                            and seal["reason"]=="drain","observation_parent")
                    parent=owner.read(previous/"authority")
                    earlier=parent["terms"]
                    require(parent["stamp"]==hashed(earlier)==older["carry"]["authority"] and
                            earlier["id"]==obj["predecessor_span"] and window_scope(obj,earlier) and
                            earlier["until"]==older["carry"]["until"] and
                            all(obj[k]==earlier[k] for k in ("guard","study","export","material",
                                "target","max_output","terra_limit","peak_micro_cny","flash_output",
                                "wide","window")) and
                            g.terra_spent==obj["terra_spent"] and
                            g.flash_paid_micro==obj["paid_micro_cny"] and
                            g.initiative_limit==obj["initiatives"],"observation_scope")
            if obj["schema"]==SUCCESSOR:
                if "window" in obj:
                    require(seal["ok"] and carry["inbox_start"]==older["carry"]["inbox_start"],
                            "maintenance_history")
                require(obj["allow"]==FOLLOW and g.backends["deepseek"].max_output==obj["flash_output"]
                        and (block>1 or older["carry"]["span"]==obj["predecessor_span"]
                        and older["carry"]["until"]==obj["until"] and seal["reason"]=="drain"),
                        "successor_history")
            if obj["schema"]==period_queue.SCHEMA:
                require(obj["allow"]==period_queue.ALLOW and
                        g.backends["deepseek"].max_output==obj["flash_output"] and
                        carry["inbox_start"]==older["carry"]["inbox_start"] and
                        (block>1 and seal["ok"] or block==1 and not seal["ok"] and
                         period_queue.linked(prev,older,frame,seal,info)),"queue_history")
            if obj["schema"]==REVIEW:
                require(obj["allow"]==RESUME and g.backends["deepseek"].max_output==obj["flash_output"]
                        and (block>1 or seal["ok"] is False),"incident_history")
            if obj["schema"]==period_window.SCHEMA:
                require(obj["allow"]==period_window.ALLOW and
                        g.backends["deepseek"].max_output==obj["flash_output"] and
                        (block>1 and carry["inbox_start"]==older["carry"]["inbox_start"] or
                         block==1 and seal["ok"] is False and frame["mail"]["fault"]),"inbox_history")
            require(block>0 and g.terra_spent is not None and
                    obj["schema"] in (SCHEMA,SUCCESSOR,REVIEW,period_window.SCHEMA,OBSERVE,period_queue.SCHEMA,*period_epoch.SCHEMAS) and
                    auth["stamp"]==carry["authority"]==hashed(obj) and
                    obj["guard"]==info["original_guard"] and obj["id"]==carry["span"] and
                    obj["generation"]+block-1==info["previous"] and
                    auth["started"]<=info["start"] and info["end"]<=carry["until"]==obj["until"]
                    and period_epoch.valid_clock(obj,auth["started"]) and
                    (boundary or carry["origin"]==older["carry"]["origin"]) and
                    (block==1 and obj["previous"]==ident or block>1 and
                     older["carry"]["authority"]==auth["stamp"] and
                     older["carry"]["block"]==block-1),"span_history")
            if boundary:
                return
        else:
            require(older["end"]==info["end"] and
                    0<info["end"]-carry["origin"]<=10800,"predecessor")
        require(carry["origin"]<=older["start"],"predecessor")
        path,info,g=prev,older,prior
        yield (path,info,g),frame


def owner_entries(base,guard):
    from sandbox import period_status
    current=period_status.current(base,guard)
    target=current[1].get("carry",{}).get("target")
    if not target or (current[0]/"owner-revoked").exists():
        return
    yield from device_entries(base,current)
    for older,_ in prior_periods(current):
        if older[1].get("carry",{}).get("target")!=target or (older[0]/"owner-revoked").exists():
            return
        yield from device_entries(base,older)


def device_entries(base,current):
    """Only receipt-bound display records for the original device. No content scans."""
    from sandbox import period_status,managed_period as owner
    from sandbox.period_pair import DISPLAY, ORIGINAL
    from sandbox.period_observer import FORMAT, VERBATIM, returned, visible
    path,info,g=current
    carry=info.get("carry",{})
    if (g.purpose!="private" or g.flash_paid_micro is None or carry.get("material") not in (DISPLAY,ORIGINAL) or
            not re.fullmatch("[a-f0-9]{64}",carry.get("target") or "") or
            os.path.lexists(path/"owner-revoked")):
        return
    active=period_status.locked(base,path)
    for src in sorted(path.glob("owner-???"),reverse=True)[:g.calls]:
        try:
            if os.path.lexists(path/"owner-revoked"):
                return
            original=carry["material"]==ORIGINAL
            row=owner.read(src,CAP)
            i=count(row["n"],g.calls)
            b=owner.read(path/f"reservation-{i:03}")
            require(i>0 and row.pop("proof")==hashed(row) and row["schema"]==(VERBATIM if original else FORMAT)
                    and src.name==f"owner-{i:03}" and b["ordinal"]==i and b["provider"]=="deepseek"
                    and b["policy"]==g.fingerprint and b["grant"]==row["grant"]==g.id
                    and b["request"]==uid(row["request"]) and b["role"]=="monolith"
                    and row["target"]==carry["target"],"attachment")
            receipt=path/f"receipt-{i:03}"
            status=known(row["state"],("partial","complete","empty","withheld","interrupted"))
            require(status,"attachment_state")
            if row["receipt"] is not None:
                r=owner.read(receipt)
                require(hashed(r)==row["receipt"] and r["request"]==b["request"] and
                        r["grant"]==g.id and r["provider"]=="deepseek","attachment_binding")
                if not returned(r) or (r["state"]!="completed" and not original):
                    status="interrupted"
                if original and status=="complete":
                    counts=(r.get("protocol") or {}).get("counts") or {}
                    require(counts.get("reasoning")==len(row["text"].encode()),"attachment_length")
                require(status!="partial","receipt_partial")
            elif status=="complete":
                continue
            elif not active or receipt.exists():
                status="interrupted"
            reason=known(row.get("mask"),MASKS)
            value=None
            if status in ("complete","partial"):
                value,checked=visible(row["text"])
                reason=reason or checked
            if not value and status in ("partial","complete"):
                status="withheld"
            yield dict(entry=entry_key(g.id,i,b["request"]),target=row["target"],
                       state=status,text=value or "",n=i,final=row["receipt"] is not None or not active,
                       mask=reason or ("legacy" if status=="withheld" else None))
        except Exception:
            continue


def refusal_label(receipt, cap):
    """Show only measured terminal categories. Never relay remote error strings."""
    from pisces_h01.continuity.ledger import metered_refusal
    if metered_refusal(receipt, cap):
        return {"incomplete_content_filter": "provider_filter",
                "idle_timeout": "provider_idle_timeout",
                "incomplete_insufficient_system_resource": "provider_resource",
                "empty_response": "empty_response"}.get(receipt["reason"], "unusable_response")


def call_log(current,active):
    """Operator-side receipts, including work that has not yielded a display card."""
    from sandbox import managed_period as owner, period_status
    path,info,g=current
    presentations={}
    posts=period_status.messages(path,g,{},presentations=presentations)[1]
    evidence=[]
    if (path/"drained").exists():
        frame=owner.read(path/"drained")
        if frame.get("activity") is not None:
            _,frame=owner.receipts(path)
            evidence=frame["activity"]
            require(type(evidence) is list and len(evidence)==len(frame["proof"]),"activity_binding")
    rows=[]
    starts={}
    for x in period_status.usage_rows(path,g):
        n=x["ordinal"]
        rec=owner.read(path/f"receipt-{n:03}") if x["end"] is not None else {}
        p=rec.get("protocol") or {}
        count=(p.get("counts") or {}).get("calls")
        feedback=(p.get("manifest") or {}).get("tools")
        item=dict(x["sample"],n=n,at=x["start"]//1000,provider=x["provider"],cap=x["cap"],
                  group_start=starts.setdefault(x["segment"],n),
                  posts=[list(t) for t in posts.get(x["id"],())],
                  proposed=count if type(count) is int and 0<=count<=32 else None,
                  carried_tools=feedback if type(feedback) is int and 0<=feedback<=4096 else None)
        if x["provider"]=="deepseek" and p.get("input_kind")=="cold" and p.get("rollover")=="context_boundary":
            item["reset"]=True
        if x["id"] in presentations:
            item["reply_texts"]=presentations[x["id"]]
        if (g.flash_paid_micro is not None and info.get("carry",{}).get("target")
                and x["provider"]=="deepseek" and item["role"]=="monolith" and
                g.purpose=="private" and not x["withdrawn"] and not (path/"owner-revoked").exists()):
            item["entry"]=entry_key(g.id,n,x["id"])
        if item["state"]=="pending" and not active:
            item["state"]="unconfirmed"
        if n<=len(evidence):
            item["actions"]=action_summary(evidence[n-1])
            if n==len(evidence) and frame.get("recovery",{}).get("schema")=="pisces.closed-feedback/1":
                item["incident"]="feedback_interrupted"
        elif x["provider"]=="deepseek" and rec and (path/f"actions-{n:03}").exists():
            try:
                info_action=owner.read(path/f"actions-{n:03}")
                if (info_action["grant"]==g.id and info_action["request"]==x["id"]
                        and info_action["receipt"]==hashed(rec)
                        and info_action["proof"]==hashed(info_action["actions"])
                        and len(info_action["actions"])==item["proposed"]):
                    item["actions"]=action_summary(info_action["actions"])
                    refusals=publication_refusals(info_action)
                    if refusals:
                        item["refusals"]=refusals
            except (OSError,ValueError,RuntimeError,KeyError,TypeError):
                pass
        if rec.get("reason") in ("inactivity","timeout","time_margin","output_limit",
                "transport_or_schema","usage_incomplete","interrupt_unconfirmed","changed_before_send"):
            item["reason"]=rec["reason"]
        if item["role"]=="monolith" and item["state"]=="rejected":
            tag=refusal_label(rec,item["cap"])
            if tag:
                item["reason"]=tag
        if rec.get("reason")=="unknown_tool" and p.get("tail")=="tool_calls":
            item["reason"]="unknown_tool"
        if rec.get("reason")=="incomplete_length" and p.get("tail")=="length":
            item["reason"]="output_limit"
        if item.get("reason")=="output_limit" and x["provider"]=="deepseek":
            bytes_seen=(p.get("counts") or {}).get("content")
            if type(bytes_seen) is int and bytes_seen==0:
                item["no_text"]=True
        rows.append(item)
    return rows


def call_view(view,current):
    """Follow only sealed, consecutive predecessors of this exact finite window."""
    from sandbox import managed_period as owner,period_timeout,period_delivery,period_revision
    path,info,g=current
    view["history"]=[]
    try:
        view["calls"]=call_log(current,view["active"])
        # Only show a coherent prefix when a reservation lands during rendering.
        view["calls"]=view["calls"][:view["reserved"]]
        for r in view["rows"]:
            items=[x for x in view["calls"] if x["group_start"]==r["checkpoint"]]
            if len(items)!=len(r["samples"]):
                continue
            for sample,entry in zip(r["samples"],items):
                sample.update({k:entry[k] for k in ("n","provider","proposed","carried_tools")})
            r["tool_requests"]=sum(x["proposed"] or 0 for x in items)
            r["carried_tools"]=max((x["carried_tools"] or 0 for x in items),default=0)
            r["withdrawn"]=sum(x["state"]=="not_submitted" for x in items)
            if items and items[-1].get("reason")=="output_limit" and r["result"]=="rejected":
                r["result"]="output_limit"
            if r["withdrawn"] and r["result"]=="rejected":
                r["result"]="not_submitted"
            if r["result"]=="budget" and items and items[-1]["provider"]=="deepseek":
                other=view.get("providers",{}).get("deepseek",{})
                if view["reserved"]<view["requests"]:
                    if other.get("only_amount") and other["committed_micro"]+other["max_next_micro"]>other["cap_micro"]:
                        r["result"]="money_limit"
                    elif not other.get("only_amount") and other.get("calls")==other.get("limit"):
                        r["result"]="flash_limit"
        from sandbox.period_cards import cards
        target=info.get("carry",{}).get("target")
        access=bool(target and not (path/"owner-revoked").exists())
        for older,frame in prior_periods(current):
            prev,old,prior=older
            items=call_log(older,False)
            # prior_periods accepted this failed predecessor only after checking
            # the explicit handoff and the exact sealed terminal receipt.
            if (items and frame.get("summary",{}).get("phase")=="segment_failed"
                    and (seal:=owner.read(prev/"sealed"))["ok"] is False):
                if prior.managed_image and len(items)>=2 and items[-1]["role"]=="notes" and (
                        items[-1]["state"]=="not_submitted" and items[-2]["provider"]=="deepseek"):
                    items[-2]["incident"]="superseded_tool"
                elif items[-1]["provider"]=="deepseek" and items[-1]["state"]=="completed":
                    timed=(prior.managed_image and period_timeout.parent_matches(
                        seal["generation"],frame["digest"],frame["grant"],
                        old["carry"]["authority"],frame["proof"][-1]))
                    delivered=(prior.managed_image and period_delivery.parent_matches(
                        seal["generation"],frame["digest"],frame["grant"],
                        old["carry"]["authority"],frame["proof"][-1]))
                    revised=(prior.managed_image and period_revision.parent_matches(
                        seal["generation"],frame["digest"],frame["grant"],
                        old["carry"]["authority"],frame["proof"][-1]))
                    items[-1]["incident"]=("pending_revision" if revised else
                                           "late_delivery" if delivered else
                                           "staged_timeout" if timed else "protected_refusal")
            access=bool(access and old.get("carry",{}).get("target")==target
                        and not (prev/"owner-revoked").exists())
            if not access:
                for x in items:
                    x.pop("entry",None)
            local=frame.get("recovery",{}).get("local_slots",0)
            require(type(local) is int and local in (0,1,2),"local_slots")
            # Only the same filtered display cards that were visible live. No HOME queries.
            recent=[]
            if access:
                for idx,at,finish,card in sorted(cards(prev,prior).values(),reverse=True):
                    if card["notes"]:
                        recent.append(dict(index=idx,at=at//1000,finish=finish,
                                           notes=fit(card["notes"],1600)))
                        if len(recent)==3:
                            break
            view["history"].append(dict(at=old["start"],calls=items,recent=recent,
                missing_local=local-int(bool(frame.get("recovery",{}).get("outer")))))
    except Exception:
        # Faults in this optional projection must not hide the control-plane status.
        view["call_incomplete"]=True


class Readout:
    def __init__(self, slot):
        self.slot = slot
        self.cached = self.last = None
        self.extra = {}
        self.retry = self.fresh = 0

    def snapshot(self):
        if time.monotonic() < self.fresh and self.last:
            return self.last
        base, guard = vault.layout(self.slot)
        autonomy = mounted_snapshot()
        if os.path.lexists(base/"continuity.owner"):
            from sandbox import period_status
            current=period_status.current(base,guard)
            view=period_status.snapshot(base,current,display=True)
            call_view(view,current)
            if autonomy is not None:
                view["autonomy"] = autonomy
            payload=canonical(view).encode()
            while len(payload)>=CAP and view["history"]:
                view["history"].pop()
                view["history_limited"]=True
                payload=canonical(view).encode()
            require(len(payload)<CAP,"size")
            self.last=payload
            self.fresh=time.monotonic()+1.2
            return payload
        s = focus.status(self.slot,detailed=True)
        if s.get("started") is False:
            empty = dict(status="empty")
            if autonomy is not None:
                empty["autonomy"] = autonomy
            return canonical(empty).encode()
        capacity=vault.classic_limit(base)
        end = count(s["previous"]+s["completed"]+len(s.get("dialogs",[])),capacity)
        key = guard["instance"],end,s["previous"]
        if self.cached and self.cached[0] != key[0]:
            self.extra, self.cached, self.retry = {}, None, 0
        if self.cached != key and time.monotonic() >= self.retry:
            try:
                self.extra = details(self.slot,end,s["previous"])
                self.cached = key
                self.retry = 0
            except Exception:
                self.retry = time.monotonic()+30
        now = int(time.time())
        state = build(s,now,live_work(base,s,end),self.extra,capacity)
        if autonomy is not None:
            state["autonomy"] = autonomy
        state["checked"] = self.cached == key
        if self.cached and self.cached[2]==s["previous"]:
            prior=max((i for i,x in self.extra.items() if i<=s["previous"] and x.get("notes")),default=0)
            if prior:
                state["previous_notes"]=self.extra[prior]["notes"]
        payload = canonical(state).encode()
        require(len(payload) < CAP, "size")
        self.last = payload
        self.fresh = time.monotonic()+1.2
        return payload


def serve(slot):
    require(not os.getuid() and os.environ.get("LISTEN_PID")==str(os.getpid())
            and os.environ.get("LISTEN_FDS")=="1", "socket")
    reader = Readout(slot)
    with socket.socket(fileno=3) as listener:
        listener.settimeout(120)
        while True:
            try:
                conn,_ = listener.accept()
            except TimeoutError:
                return
            # One-way. There is no parser for client bytes on this side.
            with conn:
                try:
                    conn.settimeout(2)
                    payload=reader.snapshot()
                    conn.sendall(payload+b"\n")
                    if b'"entry":' in payload:
                        for item in owner_entries(*vault.layout(slot)):
                            conn.sendall(canonical(item).encode()+b"\n")
                except Exception:
                    pass


if __name__ == "__main__":
    if sys.argv[1:] == ["--sealed"]:
        sealed(*parse(sys.stdin.buffer.read(131073),131072))
    elif len(sys.argv)==3 and sys.argv[1]=="--owner":
        serve(sys.argv[2])
    else:
        sys.exit(2)
