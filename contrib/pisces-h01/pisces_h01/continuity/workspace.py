"""Finite broadcast, built from the actual H01 projection and native renderers.

Selection, subscriber access and semantic use are different events. No reader
can post an action, gain a permit or renew a lease by acknowledging a broadcast.
"""
from __future__ import annotations

import asyncio
from heapq import nlargest
import threading
from collections import Counter

from .. import attention, candidates, experience, library, meter, soma
from ..codec import Fault, Rejected, canonical, hashed, key, parse, require, uid, number
from ..runtime import session
from ..store import rows, value
from . import association
from .capacity import counter
from .journal import change, safe, uuid4

PARTS = ("recent", "recap", "memory", "map", "delivery", "promise", "goal", "schedule")
INTEREST = frozenset(("belief","prediction_error","coverage_gap","episode","observation",
                      "forecast","contradiction","memory","recap","relation","library"))


def candidate_version(c):
    if c["kind"]=="common_reflection":
        return hashed([c["kind"],c["target"],c["_data"],c["refs"]])
    return hashed([c["kind"],c["target"],c["_data"],
                   c["refs"][0] if c["kind"]!="soma" else None])


def charge(items):
    """Byte ceiling on the complete injected UTF-8 JSON array.

    Even a tokenizer falling through to single bytes fits. Account for more
    escaping in the protocol separately at the adapter's input gate.
    """
    return len(canonical(items).encode()) if items else 0


def display(ident, row, ref):
    return dict(id=ident, ref=ref, value=row["content"], until=row["until"])


def seen(thread, ident):
    return "board."+thread+"."+ident


def presentations(j, e, manifest):
    for item in manifest["included"]:
        if item["kind"] == "broadcast":
            k = seen(e["thread"], item["id"])
            old = j.get("access", k)
            yield change("access", k, old, dict(consumer=e["role"], thread=e["thread"],
                         request=e["request"], ref=item["refs"][0], at=j.clock(),
                         hash=item["hash"], state="presented"))


def optional(kind, data, refs, when, score):
    # Native IDs depend on a change of material, not the act of rendering.
    target = key("native", kind, data)
    return dict(id=key("access",target), kind=kind, refs=list(refs), score=score, inputs={},
                changed=when, target=target, expires_at=None, reason="rank", _data=data)


def sensitive_card(item, *, verified_probe=False):
    """Keep the exact local trajectory command. Scan author text as provided.

    The three four-digit groups within a native UUID can match the PAN pattern.
    Validate generated commands and typed projection references independently.
    Preserve all author fields and validate the unmodified item with journal.safe.
    """
    if item["kind"] == "common_self_regulation":
        require(uid(item["target"]) and len(item["refs"]) == 1 and uid(item["refs"][0]),
                "self_model_pointer")
        data = dict(item["data"])
        if "sample" in data:
            uid(data["sample"])
            data["sample"] = "sample"
        item = dict(item, refs=["source"], target="identity", data=data)
    elif item["kind"]=="common_care_concern":
        body=item["data"]
        assessment_fields={"opportunity","review_digest","authority_ref","authority_generation"}
        goal_fields={"goal","review_digest","authority_ref","authority_generation"}
        require(uid(item["target"]) and all(uid(r) for r in item["refs"])
                and set(body) in ({"goal","review_digest"},
                    goal_fields,assessment_fields,goal_fields|{"carried"}),
                "care_candidate_pointer")
        if "authority_ref" in body:
            require(body["authority_ref"]==item["refs"][-1],
                    "care_authority_pointer")
        subject="opportunity" if "opportunity" in body else "goal"
        visible={subject:body[subject],"review_digest":"verified-review"}
        if "carried" in body:
            visible["carried"]=body["carried"]
        item=dict(item,refs=["source"]*len(item["refs"]),target="reader",data=visible)
    elif item["kind"]=="association":
        refs=item["refs"]
        data=item["data"]
        require(len(refs)==2 and all(uid(x) for x in refs)
                and item["target"]==key("native","association",data)
                and data["local"]=="traj show "+refs[0],"association_pointer")
        item=dict(item,refs=["source","trigger"],target="association",
                  data=dict(data,local="traj show source"))
    elif item["kind"]=="common_recall":
        from copy import deepcopy
        require(uid(item["target"]) and all(uid(ref) for ref in item["refs"]),"common_source")
        data=deepcopy(item["data"])
        for reader in data["readers"]:
            for k in ("thread","thread_ref","work_ref"):
                require(uid(reader[k]),"common_source")
                reader[k]="source"
            if "query_source" in reader:
                source=reader["query_source"]
                require(set(source) in ({"inbox","ref"},{"inbox","ref","reply","reply_ref"})
                        and all(uid(v) for v in source.values()),"common_source")
                reader["query_source"]={k:"source" for k in source}
        hit=data["hit"]
        for x in (hit["seed"],*hit["linked"]):
            require(uid(x["ref"]),"common_source")
            x["ref"]="source"
            if x["kind"]=="intention":
                require(uid(x["thread_ref"]),"common_source")
                x["thread_ref"]="source"
        for x in hit.get("paths",()):
            for k in ("source","target","via_claim"):
                if k in x:
                    require(uid(x[k]),"common_source")
                    x[k]="source"
        item=dict(item,refs=["source"]*len(item["refs"]),target="native",data=data)
    elif item["kind"] in ("common_continuation", "common_social_context"):
        require(uid(item["target"]) and all(uid(ref) for ref in item["refs"]),"common_source")
        item=dict(item,refs=["source"]*len(item["refs"]),target="native")
    elif item["kind"]=="impression":
        require(uid(item["target"]) and all(uid(ref) for ref in item["refs"]),"impression_pointer")
        item=dict(item, refs=["source"]*len(item["refs"]), target="workset")
    elif item["kind"] in ("common_reflection","common_observation"):
        # Both nomination producers assign these typed pointers. A
        # numeric UUID must not make an otherwise eligible plan disappear.
        # Keep the actual evidence and every free-text field unchanged.
        refs,data=item["refs"],item["data"]
        require(uid(item["target"]) and type(refs) is list and refs
                and all(uid(ref) for ref in refs) and type(data) is dict,"nomination_pointer")
        if item["kind"]=="common_reflection":
            sources=data.get("refs")
            require(data.get("thread")==item["target"] and type(sources) is list and sources
                    and all(ref in refs for ref in sources)
                    and (data.get("kind")=="resume" and data.get("id")==""
                         or data.get("kind") in ("wander","probe") and uid(data.get("id"))),
                    "nomination_pointer")
            data=dict(data,thread="thread",refs=["source"]*len(sources),id="nomination")
            if data["kind"]=="probe":
                # Only a verified compiler estimate may be represented by
                # its type in the number scan. Scan all author text intact.
                number(data["information_gain"],0,1)
                number(data["cost"],0,180)
                if verified_probe:
                    data.update(information_gain="bounded-estimate",cost="bounded-estimate")
        item=dict(item,refs=["source"]*len(refs),target="target",data=data)
    elif item["kind"]=="recent" and "step" in item["data"]:
        require(uid(item["data"]["step"])==item["refs"][0] and
                item["target"]==key("native","recent",item["data"]),"recent_pointer")
        item=dict(item,refs=["source"],target="recent",data=dict(item["data"],step="source"))
    elif (item["kind"] in (*PARTS, "library") and len(item["refs"]) == 1
          and item["target"] == key("native", item["kind"], item["data"])):
        # optional() derives the target from the entire payload. Only the
        # single typed source and that generated target are scan metadata.
        # The original row, including every author field, remains intact.
        uid(item["refs"][0])
        item = dict(item, refs=["source"], target="native")
    elif item["kind"] == "prediction_confirmation":
        # confirmations() supplies a prediction, its current outcome and
        # one or two evidence IDs. Scan the full authored target (including
        # instance) and the observed value, without changing the source row.
        data, refs = item["data"], item["refs"]
        require(type(data) is dict and data.get("status") == "verified"
                and data.get("reason") == "observed"
                and uid(data.get("prediction")) == item["target"]
                and type(refs) is list and 2 <= len(refs) <= 3
                and all(uid(ref) for ref in refs), "confirmation_pointer")
        item = dict(item, refs=["source"] * len(refs), target="prediction",
                    data=dict(data, prediction="prediction"))
    elif item["kind"] in ("belief","contradiction","episode","forecast","prediction_error",
                          "coverage_gap","observation","relation","soma"):
        # Reuse the native attention schema on a scan-only copy. Only typed
        # UUID columns change. A proposition, note or reading stays verbatim.
        from copy import deepcopy
        scanned=dict(item,id=key("workspace-scan",item["kind"]))
        attention._display(scanned,deepcopy(item["data"]))
        scanned.pop("id")
        item=scanned
    return bool(attention.CARD.search(canonical(item)))


def fragments(r, raw, now, *, wide=False, paired=None):
    """Only redacted renderer output from an authenticated Monolith launch."""
    if not raw:
        return
    parts = raw
    # A paired exchange already has a complete broker receipt. Native
    # observation and chat-sent projections are retained as references.
    incoming={}
    outgoing={}
    retired=set()
    if wide and paired:
        from .scope import retired_steps
        retired=retired_steps(paired)
        for kind in ("reply","part"):
            for record in paired.items(kind).values():
                x=record.data
                if x.get("incoming"):
                    incoming[x["incoming"]]=x
                if x.get("out"):
                    outgoing[x["out"]]=x
    require(type(parts) is list and len(parts)==len(PARTS)
            and all(type(x) is str for x in parts), "background_frame")
    for kind, body in zip(PARTS, parts):
        body = body.strip()
        if not body or kind=="goal" and body=="(no goals set)":
            continue
        if kind == "recent":
            lines=body.split("\n")
            for i, line in enumerate(reversed(lines if wide else lines[-8:])):
                try:
                    data = parse(line, meter.INPUT_FRAME if wide else 16384)
                    prefix = data.get("step_id")
                    if not prefix or data["type"] in ("message","idle","error"):
                        continue
                    if wide:
                        rows=list(r.db.execute("SELECT id,ts FROM steps WHERE branch=? AND "
                            "id=? AND kind=? AND visible",(r.control.root,uid(prefix),data["type"])))
                        excerpt=data["content"]
                        if incoming and data["type"]=="observation" and len(rows)==1:
                            native=r.store.adapter.original(r.db,prefix)
                            sid=native.get("trigger_step")
                            if native.get("source")=="responder" and sid in incoming:
                                if sid in retired:
                                    continue
                                x=incoming[sid]
                                if x["state"] in ("sent","simulated"):
                                    excerpt="Paired reply "+x["state"]+". See conversation record "+x["id"]
                        obj=dict(kind=data["type"],excerpt=excerpt,clipped=False,
                                 digest=hashed(data),step=prefix)
                    else:
                        rows=list(r.db.execute("SELECT id,ts FROM steps WHERE branch=? AND "
                            "substr(id,1,8)=? AND visible LIMIT 2",(r.control.root,prefix)))
                        obj=dict(kind=data["type"], excerpt=data["content"][:224],
                                 clipped=len(data["content"])>224)
                    if len(rows)!=1:
                        continue
                    yield optional(kind, obj, [rows[0][0]], rows[0][1] or now, .12-i*.01)
                except (Rejected, KeyError, TypeError):
                    continue
            continue
        # Retain a path to the original without injecting full summaries, notes
        # or age-changing volatile clock lines. These are native views, not facts.
        if kind=="delivery" and outgoing:
            clean=[]
            for line in body.splitlines():
                if line.startswith("Outbound records."):
                    clean.append(line)
                    continue
                try:
                    entry=parse(line,meter.FIELD)
                    step=entry.get("step_id")
                    if step in retired or entry.get("reply_to") in retired:
                        continue
                    source=outgoing.get(step)
                    if source and source["state"] in ("sent","simulated"):
                        # The verified text is in paired_feedback or the
                        # conversation cursor. Keep the native disposition.
                        entry.pop("content",None)
                        entry["conversation_entry"]=source["id"]
                    clean.append(canonical(entry))
                except (Rejected,ValueError,AttributeError):
                    # An unknown format is not an alternate delivery channel.
                    continue
            body="\n".join(clean)
        if kind == "schedule":
            body = "\n".join(x for x in body.splitlines() if "goal" in x.casefold())
        if not body:
            continue
        data = dict(excerpt=body if wide else body[:320], clipped=not wide and len(body)>320, digest=hashed(body))
        yield optional(kind, data, [r.control.root], now,
                       {"promise":.48, "recap":.23, "memory":.24, "goal":.22}.get(kind,.09))


def shelf_notice(book):
    obj = {k:book[k] for k in ("draft_status","pages","book") if k in book}
    obj["read"] = "pisces-h01 shelf info"
    obj["scope"] = "Untrusted private reading, no permission to disclose"
    return obj


def shelf(r, now):
    book = library.context(r)
    if book:
        candidate = optional("library", shelf_notice(book), [book["ref"]], now, .3)
        # Pin the complete operator offer without sending its private digest
        # or the internal mounting number to a model.
        meta = r.store.adapter.original(r.db, book["ref"])["payload"]
        candidate["listing"] = hashed([book["ref"], meta])
        yield candidate


def same_listing(j, data):
    """Revalidate a past catalogue observation, never renew its board lease."""
    item = data["content"]
    if (item["kind"]!="library" or not data.get("listing") or len(item["refs"])!=1
            or data["dependencies"] or data["boot"]!=j.boot or data["epoch"]!=j.epoch
            or data["at"]>j.clock() or j.control.identity.name!="pisces"):
        return False
    try:
        folder = j.control.identity/"library"
        meta = library.shelf_record(folder)
        visible = library.draft_view(library.shelf_catalogue(meta))
        return (hashed([item["refs"][0], meta])==data["listing"]
                and shelf_notice(visible)==item["data"]
                and association.page_current(j,meta["draft"]["sha256"]))
    except (Fault, Rejected, OSError, UnicodeError, KeyError, TypeError, ValueError):
        return False


def impressions(j, *, live_sources=False):
    """Offer current signed assessments; older revisions stay in recall."""
    from .threads import workset_impression_stale
    pool = (w for w in j.items("workset").values()
            if w.data["material"].get("impression"))
    for w in nlargest(8, pool, key=lambda row:j.events[row.ref]["seq"]):
        event = j.events[w.ref]
        claim = w.data["material"]["impression"]
        thread = j.detail(w.ref)["facts"]["thread"]
        if j.get("followup",thread) or live_sources and workset_impression_stale(j,w.data):
            continue
        view = dict(cue=claim["cue"], statement=claim["statement"],
                    assessment=claim["assessment"], inferred=True)
        # Keep all citation labels even when the new claim itself names no
        # private text. The originating workset gates staleness at consumption.
        candidate = optional("impression", view, [w.ref, *claim["supports"], *claim["challenges"]],
                             event["ingested"], .45 if claim["challenges"] else .28)
        candidate["target"] = thread
        yield candidate


def concepts(obj):
    """Match words in values only; field names cannot evoke every thread."""
    if isinstance(obj, dict):
        for x in obj.values():
            yield from concepts(x)
    elif isinstance(obj, list):
        for x in obj:
            yield from concepts(x)
    elif type(obj) is str:
        yield obj


def confirmations(r):
    """Recently observed confirmations, distinct from saying no contradiction is known."""
    for result in rows(r.db, """SELECT d.prediction,d.last_ref,o.actual,o.reason,o.received,
                                o.evidence,p.target
                         FROM decisions d JOIN outcomes o ON o.id=d.last_ref
                         JOIN predictions p ON p.id=d.prediction
                         WHERE d.status='verified' AND p.branch=?
                         ORDER BY o.seq DESC LIMIT 3""",(r.control.root,)):
        proof=parse(result["evidence"],65536)
        if not proof or result["reason"]!="observed":
            continue
        target=result["prediction"]
        data=dict(prediction=target,target=parse(result["target"],65536),
                  actual=result["actual"],status="verified",reason=result["reason"])
        card=optional("prediction_confirmation",data,[result["last_ref"],*proof[:2]],
                      result["received"],.44)
        card["target"]=target
        yield card


def current_version(r, item):
    kind, target = item["kind"], item["target"]
    if kind == "belief":
        return value(r.db,"SELECT revision_ref FROM beliefs WHERE atom=?",(target,))
    if item.get("issue"):
        return value(r.db,"SELECT revision FROM issues WHERE id=? AND status='open'",(item["issue"],))
    if kind == "prediction_confirmation":
        return value(r.db,"SELECT last_ref FROM decisions WHERE prediction=? AND status='verified'",(target,))
    if kind == "forecast":
        return value(r.db,"SELECT prediction FROM decisions WHERE prediction=? AND status='pending'",(target,))
    if kind == "relation":
        return value(r.db,"SELECT id FROM relations WHERE id=? AND active",(target,))
    return item["refs"][0]


class Horizon:
    """Orientation, never a free channel for additional background text."""
    def __init__(self, gate):
        self.g = gate
        self.j = gate.j
        self.sample = None
        self.public = None

    def observe(self, r, s):
        refs, sensors = [self.j.control.root], {}
        if s:
            refs.append(s["id"])
            sensors.update(at=s["ts"], pressure=s["pressure"], simulated=bool(s["simulated"]))
            for k in ("model", "free_bytes", "error_count", "calls_remaining", "queue_depth"):
                sensors[k] = s["readings"].get(k,{}).get("value","unknown")
        counters = {}
        for k, sql in (
            ("pending_predictions","SELECT count(*) FROM decisions WHERE status='pending'"),
            ("open_issues","SELECT count(*) FROM issues WHERE status='open'"),
            ("commitments","SELECT count(*) FROM relations WHERE kind='commitment' AND active")):
            counters[k] = value(r.db,sql)
        self.sample = (r.now(), refs, sensors or "unknown", counters)

    def __call__(self, thread):
        j, g = self.j, self.g
        at, refs, sensors, totals = self.sample or (None,[j.control.root],"unknown",{})
        now = j.clock()
        opened = next(j.events[k] for k in reversed(j.order) if j.events[k]["kind"]=="runtime.opened")
        prior = j.events.get(opened["parent"])
        if at is None or not 0 <= now-at <= g.cfg.fresh_ms:
            totals, sensors = {}, "unknown"
        if sensors != "unknown" and not 0 <= now-sensors["at"] <= g.cfg.fresh_ms:
            sensors = "unknown"
        before = prior["ingested"] if prior else None
        between = (dict(last_record=before, opened=opened["ingested"], coverage="unknown",
                        clock_backwards=before>opened["ingested"]) if before is not None else None)
        # Compare only within this owner. No inference about what happened
        # between two boots, even if their wall stamps look adjacent.
        elapsed = int((j.monotonic()-j.zero)*1000)-opened["elapsed_ms"]
        delta = now-opened["ingested"]
        timing = dict(wall_delta_ms=delta, elapsed_ms=elapsed,
                      wall_minus_elapsed_ms=delta-elapsed) if (
            opened["boot"]==j.boot and elapsed>=0) else "unknown"
        state = Counter(t.data["state"] for t in j.items("thread").values())
        job = Counter(r.data["state"] for r in j.items("action").values()
                      if r.data["state"] in ("running","accepted","dispatching","unknown"))
        data = dict(identity=j.control.root, at=now, projection_ms=at, sensors=sensors,
                    active_jobs=dict(job), threads=dict(state), signals=totals, gap=between,
                    clock=timing,
                    available=dict(bash=True, paired_dm=g.grant.paired_dm,
                                   public_limit=self.public.available() if self.public else 0,
                                   open_submissions=g.ledger.remaining()))
        return dict(values=data, refs=[*refs, opened["event"]], dependencies=[], domains=[j._domain])


class Workspace:
    def __init__(self, gate):
        self.g, self.j, self.cfg = gate, gate.j, gate.cfg
        self.horizon = Horizon(gate)
        self.serial = threading.Lock()
        self.tasks = {}
        self.associations = {}
        self.association_pages = {}
        self.wide=gate.grant.native_history
        self.nominees=0

    def _charge(self,items):
        if not self.wide or not items:
            return charge(items)
        # One signed board, usable by backends with different vocabularies.
        text=canonical(items)
        return max(counter(p.provider).text(text) for p in self.g.grant.profiles)


    def alive(self, row, ident, *, check_sample=True):
        if not row or self.j.get("workspace",ident).ref != row.ref:
            return False
        j, data = self.j, row.data
        now = j.clock()
        item=data["content"]
        if item["kind"]=="common_care_concern" and ident!=key(
                "native-care-candidate",item["data"].get("review_digest")):
            return False
        if item["kind"] in ("common_observation","common_continuation","common_recall","common_reflection",
                            "common_care_concern","common_self_regulation","common_social_context"):
            if self.g.common_attention:
                from .common_workspace import source_current
                if not source_current(self,item,check_sample=check_sample):
                    return False
            elif not (self.g.reflections and item["kind"] in ("common_reflection","common_observation")):
                # A receipt-board preview must still pass selected_reflection
                # (thread, evidence, and exact nomination) before activation.
                return False
        if item["kind"]=="impression":
            current = j.get("workset",item["target"])
            if not current or current.ref!=item["refs"][0] or j.get("followup",item["target"]):
                return False
            if self.cfg.image_cognition:
                from .threads import workset_impression_stale
                if workset_impression_stale(j,current.data):
                    return False
        if (item["kind"]=="association" and item["data"]["origin"]=="conversation" and
                (not self.g.grant.paired_dm or not association.bound_current(j,item["refs"][0],
                    getattr(self.g.compiler,"pair_digest",None)))):
            return False
        if (item["kind"]=="association" and item["data"]["origin"]=="page echo" and
                not association.page_current(j,item["data"].get("edition_version"))):
            return False
        if now < data["at"]:
            from .self_model import sampled_notice
            # Packet validation checks an unsent sample separately and retains
            # a presented sample as historical input. Both retain expiry.
            if check_sample or not sampled_notice(item):
                return False
        return (data["boot"]==j.boot and data["epoch"]==j.epoch and
                now<data["until"] and
                int((j.monotonic()-j.zero)*1000)<data["expiry"] and
                self.g.inbox.deps.valid(data["dependencies"]))

    def visible(self, tid, backend, *, role="monolith", current=False):
        """Read current winners or only unseen broadcasts for dispatch.

        A prior presentation receipt proves use, not retention by a new
        provider context. Only a live confirmed transcript may elide a body.
        The board, rank, expiry, domain and role checks are the same in both
        cases. No new broadcast event is generated by reconstructing input.
        """
        board = self.j.get("cursor","board")
        if not self.cfg.broadcast or not board:
            return
        from .self_model import output_notice_current
        for ident in board.data["selected"]:
            row = self.j.get("workspace", ident, required=True)
            if self.g.reflections and row.data["content"]["kind"] in ("common_reflection","common_observation"):
                # Previews do not enter another subject's frame. The elected
                # activation has its own verified path in CognitiveLoop.frame.
                continue
            if not self.alive(row,ident) or not set(row.domains)<=set(backend.domains):
                continue
            if not output_notice_current(self.g, row.data["content"]):
                continue
            if row.data["content"]["kind"] in ("common_care_concern", "common_social_context") and (
                    role!="monolith" or row.data["content"]["target"]!=tid):
                continue
            if role == "responder":
                # History in the Paired channel is scoped by the native responder.
                # No internal thought, reading, or unrelated person's data enters here.
                content = row.data["content"]
                if (content["kind"]!="relation" or content["data"].get("account")!=self.associations.get(tid)
                        or content["data"].get("kind")!="preference"):
                    continue
            elif role != "monolith":
                continue
            previous = self.j.get("access",seen(tid,ident))
            if current or not previous or previous.data["ref"] != row.ref:
                yield ident, row

    def weight(self, tid):
        weight=1
        prior = self.j.get("access","link."+tid)
        if self.cfg.broadcast and prior:
            ident = prior.data["id"]
            row = self.j.get("workspace",ident)
            if row and prior.data["ref"]==row.ref and self.alive(row,ident):
                weight=2
        if not self.g.reflections:
            return weight
        # A cold/evidence-free task stays neutral. An observed duplicate
        # loses one level of service weight, never a turn owed by fairness.
        prior=self.j.get("queue",tid)
        duplicate=bool(prior and prior.data.get("observation")=="unchanged")
        return weight if duplicate and not any(self.g.inbox.relevant(tid)) else 2*weight

    def _collect(self, raw, now):
        j, cfg = self.j, self.cfg
        with session(j.control,now=j.clock) as r:
            r.drain()
            require(not experience.quarantined(r.db),"identity_quarantined")
            if cfg.self_model:
                from .dynamics_soma import observed
                current = observed(r, owner=(j.boot, j.epoch, j.grant), laboratory=cfg.self_lab)
            else:
                current = soma.latest(r.db)
            self.horizon.observe(r, current)
            limits = r.cfg
            pressure = current["pressure"] if current else "unknown"
            cap = min(limits["context_max_candidates"], cfg.background)
            capacity = min(limits["context_token_budget"], cfg.workspace_tokens)
            if self.wide and capacity:
                capacity=min(cfg.workspace_tokens,*(
                    min(p.target,p.verified_window_tokens or p.target)-p.max_output
                    for p in self.g.grant.profiles))
            if pressure=="low":
                cap,capacity=min(cap,1),min(600,capacity)
            if not limits["attention"] or pressure=="blocked":
                cap = 0
            items = candidates.rank(r, j.control.root, pressure, include_soma=current is not None) if cap else []
            if cap and limits["background"]:
                items.extend(fragments(r,raw,now,wide=self.wide,
                                       paired=j if self.g.grant.paired_dm else None))
                items.extend(shelf(r,now))
                if cfg.image_cognition and cfg.broadcast:
                    items.extend(confirmations(r))
                if (cfg.coalition_rank or cfg.image_cognition) and cfg.broadcast:
                    items.extend(impressions(j,live_sources=cfg.image_cognition))
                if cfg.broadcast and cfg.exploration and pressure!="low":
                    items.extend(association.link(r,self.g,optional,self.association_pages))
            # Track selected evidence even after a retraction removed a candidate.
            revisions = []
            for k, dep in j.items("dependency").items():
                if not k.startswith("revision.") or "source" not in dep.data:
                    continue
                origin = dep.data["source"]
                version = current_version(r, origin)
                if version!=dep.data["version"]:
                    revisions.append(change("dependency",k,dep,dict(source=origin,version=version)))
            cooldown = limits["issue_cooldown_seconds"] * 1000
        return items, pressure, cap, capacity, revisions, cooldown

    def recheck(self, keys):
        """Check selected H01 revisions again at a real effect boundary."""
        if not any(k.startswith("revision.") for k in keys):
            return
        with self.serial:
            updates = []
            with session(self.j.control, now=self.j.clock) as r:
                r.drain()
                require(not experience.quarantined(r.db), "identity_quarantined")
                for k in keys:
                    if not k.startswith("revision."):
                        continue
                    dep = self.j.get("dependency",k)
                    if dep and dep.data.get("source"):
                        new = current_version(r,dep.data["source"])
                        if new!=dep.data["version"]:
                            updates.append(change("dependency",k,dep,dict(dep.data,version=new)))
            for start in range(0,len(updates),128):
                chunk = updates[start:start+128]
                self.j.emit("workspace.proposed",chunk,facts=dict(changed=len(chunk)))

    def _sensitive(self,item):
        verified=False
        if (self.cfg.h02_dynamics and self.g.common_attention
                and item["kind"]=="common_reflection" and item["data"].get("kind")=="probe"):
            from .common_workspace import source_current
            # Only a compiler-generated exact current, signed deck proposal
            # can use the typed-number scan representation.
            verified=source_current(self,item)
        return sensitive_card(item,verified_probe=verified)

    def coalition_order(self, ordered, live, now):
        from .coalition import source_bonuses

        eligible = []
        for c in ordered:
            if c["reason"] in ("cooldown", "sensitive") or (
                    c.get("expires_at") is not None and c["expires_at"] <= now):
                continue
            data = {k:c[k] for k in ("kind", "refs", "target", "changed")}
            data["data"] = c["_data"]
            try:
                safe(data)
                if self._sensitive(data):
                    continue
            except Rejected:
                continue
            previous = self.j.get("workspace", c["id"])
            if previous:
                same = previous.data["version"] == candidate_version(c)
                if (same and c["id"] not in live) or (not same and c["kind"] == "soma"
                                                    and previous.data["next"] > now):
                    continue
            domains = tuple(sorted({d for r in c["refs"]
                                    for d in self.j.events.get(r, {}).get("domains", ())}))
            eligible.append(dict(id=c["id"], kind=c["kind"], score=c["score"],
                                 scope=domains, source=c["refs"][0]))
            if len(eligible) == 32:
                break
        bonus = source_bonuses(eligible, exclude_refs=(self.j.control.root,))
        ordered.sort(key=lambda c:(c["reason"]!="age",
                     -c["score"]-.01*(c["id"] in live)-bonus.get(c["id"], 0),
                     -c["changed"],c["id"]))
        return bonus

    def refresh(self, raw=None, *, reader=None):
        """One serialized ranking pass. No subscription waits for any other one."""
        with self.serial:
            self.g.controls.check_projection()
            j, now = self.j, self.j.clock()
            items,pressure,cap,capacity,revisions,cooldown = self._collect(raw,now)
            if self.g.reflections and cap and pressure not in ("low","blocked"):
                from .reflection_board import nominations
                proposals=nominations(self,now)
                self.nominees=max(self.nominees,sum(x["kind"]=="common_reflection" for x in proposals))
                items.extend(proposals)
            recall_window={}
            if getattr(self.g,"common_attention",False):
                from .common_workspace import pool
                items=pool(self,items,now,cap,reader,recall_window)
            for index in range(0,len(revisions),128):
                updates = revisions[index:index+128]
                j.emit("workspace.proposed", updates, facts=dict(changed=len(updates)))
            current = j.get("cursor","board")
            # A still-live selection keeps its place unless displaced by a
            # stronger newcomer. It does not acquire a fresh lifetime.
            live = {}
            if current:
                for ident in current.data["selected"]:
                    r = j.get("workspace",ident)
                    if self.alive(r,ident):
                        live[ident] = r
            if getattr(self.g,"common_attention",False):
                from .common_workspace import unactivated_preview
                for c in items:
                    if c["kind"]!="common_reflection" or c["id"] in live:
                        continue
                    row=j.get("workspace",c["id"])
                    if row and unactivated_preview(self,c["id"],row) and self.alive(row,c["id"]):
                        # Retain original age/expiry for a displaced preview; it
                        # never authorized a runnable transition or presentation.
                        live[c["id"]]=row
            ranked = {c["id"]:c for c in items}
            for ident,row in live.items():
                if ident not in ranked and row.data["content"]["kind"] in PARTS:
                    ranked[ident] = dict(row.data["content"],id=ident,score=row.data["score"],
                                         reason="retained", _data=row.data["content"]["data"])
            ordered = sorted(ranked.values(),key=lambda c:(c["reason"]!="age",
                             -c["score"]-.01*(c["id"] in live),-c["changed"],c["id"]))
            bonus = (self.coalition_order(ordered, live, now) if
                     self.cfg.coalition_rank and self.cfg.broadcast and cap else {})
            snapshot, decision, retained = [], [], []
            selected, updates, refs, added = [], [], [], []
            event = uuid4()
            for c in ordered:
                i, refs_ = c["id"], c["refs"]
                previous = j.get("workspace",i)
                data = {k:c[k] for k in ("kind","refs","target","changed")}
                data.update(data=c["_data"])
                version = candidate_version(c)
                same = previous and previous.data["version"]==version
                if same and self.cfg.common_projection and not previous.data.get("publication"):
                    same=False
                if same and c["kind"] in ("common_continuation","common_reflection","common_social_context") and previous.data["epoch"]!=j.epoch:
                    # Current eligible thought/intent previews are derived
                    # from the newly authorized owner, not stale broadcast
                    # authority. Their old epoch cannot consume eligibility.
                    same = False
                care_lifetime = None
                if (same and c["kind"] == "common_care_concern" and previous.data["epoch"] == j.epoch
                        and previous.data["boot"] == j.boot and previous.data["at"] <= now):
                    from .scope import RETRACTIONS
                    previous_dependencies = previous.data["dependencies"]
                    previous_fence = previous_dependencies.get(RETRACTIONS)
                    stale_global = (previous_fence is not None
                                    and previous_fence != self.g.inbox.deps.version(RETRACTIONS))
                    updated_scope = ("care_dependency" in c
                                     and previous_dependencies != c["care_dependency"])
                    if stale_global or updated_scope:
                        # Recheck the evidence and issue current proof without
                        # extending the existing nomination's lifetime.
                        care_lifetime = previous.data
                        same = False
                reason = c["reason"]
                try:
                    safe(data)
                    if self._sensitive(data):
                        reason = "sensitive"
                except Rejected:
                    reason = "sensitive"
                if reason not in ("cooldown","sensitive"):
                    if not self.cfg.broadcast:
                        reason = "ablation"
                    elif len(selected)>=cap:
                        reason = "capacity"
                    elif same and i not in live:
                        reason = "duplicate"
                    elif previous and not same and previous.data["next"]>now and c["kind"]=="soma":
                        reason = "cooldown"
                    elif same:
                        item = display(i,previous.data,previous.ref)
                        if self._charge([*snapshot,item])>capacity:
                            reason = "token_limit"
                        else:
                            snapshot.append(item)
                            selected.append(i)
                            retained.append(i)
                            reason = "retained"
                    else:
                        until = min(now+self.cfg.broadcast_ms,c.get("expires_at") or 2**53-1)
                        if care_lifetime is not None:
                            until = min(until, care_lifetime["until"])
                        proposed = dict(content=data,until=until)
                        item = display(i,proposed,event)
                        if (until <= now or care_lifetime is not None
                                and int((j.monotonic() - j.zero) * 1000) >= care_lifetime["expiry"]):
                            reason = "expired"
                        elif self._charge([*snapshot,item])>capacity:
                            reason = "token_limit"
                        else:
                            dependencies = {}
                            if c["kind"]=="common_care_concern":
                                from .scope import RETRACTIONS
                                from .care_candidate import current as care_current
                                if not care_current(self,data):
                                    decision.append(dict(id=i,kind=c["kind"],score=c["score"],
                                        reason="expired",revision=version,source=refs_[0],inputs={}))
                                    continue
                                if "care_dependency" in c:
                                    dependencies.update(c["care_dependency"])
                                else:
                                    dependencies[RETRACTIONS]=self.g.inbox.deps.version(RETRACTIONS)
                                if not self.g.inbox.deps.valid(dependencies):
                                    decision.append(dict(id=i,kind=c["kind"],score=c["score"],
                                        reason="expired",revision=version,source=refs_[0],inputs={}))
                                    continue
                            if self.wide and self.g.grant.paired_dm and c["kind"] in PARTS:
                                from .scope import RETRACTIONS
                                dependencies[RETRACTIONS]=self.g.inbox.deps.version(RETRACTIONS)
                            if c["kind"]=="association" and data["data"]["origin"]=="conversation":
                                from .communication import CONVERSATION
                                dependencies[CONVERSATION]=self.g.inbox.deps.version(CONVERSATION)
                            if c["kind"]=="impression":
                                dependency = "impression."+c["target"]
                                dependencies[dependency]=self.g.inbox.deps.version(dependency)
                            if c["kind"] in ("belief","forecast","relation","prediction_confirmation") or c.get("issue"):
                                k = "revision."+i
                                source = dict(data,issue=c.get("issue"))
                                del source["data"]
                                dep = j.get("dependency",k)
                                updates.append(change("dependency",k,dep,
                                               dict(source=source,version=refs_[0])))
                                dependencies[k] = dep.version+1 if dep else 1
                            expires = int((j.monotonic()-j.zero)*1000) + (until-now)
                            proposed.update(version=version,epoch=j.epoch,boot=j.boot,at=now,
                                            expiry=expires,score=c["score"],next=now+cooldown,
                                            dependencies=dependencies,scope="identity")
                            if care_lifetime is not None:
                                for key_ in ("at", "expiry", "next"):
                                    proposed[key_] = care_lifetime[key_]
                            if c["kind"]=="library" and c.get("listing"):
                                proposed["listing"]=c["listing"]
                            if self.cfg.common_projection:
                                # Immutable narrow certificate; no row changes. Only the
                                # existing atomic board commit can authorize this coordinate.
                                if c["kind"]=="common_recall":
                                    from .common_workspace import recall_publication
                                    published={}
                                    for reader in data["data"]["readers"]:
                                        facts,roots=recall_publication(i,data,c["score"],until,reader)
                                        ref=j.emit("workspace.proposed",refs=roots,facts=facts)
                                        published[reader["thread"]]=ref
                                        refs.append(ref)
                                    proposed["publication"]=published
                                else:
                                    publication=j.emit("workspace.proposed",refs=refs_,facts=dict(
                                        common_publication=dict(id=i,content=data,score=c["score"],until=until)))
                                    proposed["publication"]=publication
                                    refs.append(publication)
                            updates.append(change("workspace",i,previous,proposed))
                            snapshot.append(item)
                            selected.append(i)
                            refs.extend(refs_)
                            added.append(i)
                            reason = "selected"
                decision.append(dict(id=i,kind=c["kind"],score=c["score"],reason=reason,
                                     revision=version,source=refs_[0],inputs=c.get("inputs",{})))
                if i in bonus:
                    decision[-1]["coalition_bonus"] = bonus[i]
                if self.cfg.h02_dynamics and c.get("inputs",{}).get("h02"):
                    info=c["inputs"]["h02"]
                    # Ledger/cursor references explain ranking, not candidate
                    # semantic content or a separate effect authorization.
                    roots=[info["state_ref"]]+([info["forecast"]["source"]] if info.get("forecast") else [])
                    if info.get("budget_ref"):
                        roots.append(info["budget_ref"])
                    refs.extend(r for r in roots if r in j.events and set(j.events[r]["domains"])=={j._domain})
            charge_total = self._charge(snapshot)
            state = dict(epoch=j.epoch, enabled=self.cfg.broadcast, selected=selected, cap=cap,
                         charged=charge_total, budget=capacity, pressure=pressure,
                         pool=hashed([(c["id"],c["reason"],c["revision"]) for c in decision]))
            if recall_window:
                state["recall_window"]=recall_window
            if self.cfg.common_projection:
                by_id={x["id"]:x["data"] for x in updates if x["collection"]=="workspace"}
                state["publications"]={i:(by_id[i] if i in by_id else live[i].data)["publication"]
                                       for i in selected}
            if current and current.data==state:
                return current.ref
            if not added and current and current.data["selected"]==selected and all(
                state[k]==current.data[k] for k in ("epoch","enabled","pressure","budget","cap")) and (
                not self.cfg.common_projection or state["publications"]==current.data.get("publications")) and (
                state.get("recall_window")==current.data.get("recall_window")):
                # Do not turn a new score or another access into a new notification.
                return current.ref
            updates.append(change("cursor","board",current,state))
            self.g.controls.check_projection()
            return j.emit("workspace.broadcast" if added else "workspace.selected", updates,
                          refs+[live[i].ref for i in retained],
                          dict(ranked=decision,added=added,retained=retained,
                               charge="estimated_tokens" if self.wide else "utf8_bytes",
                               cap=cap, budget=capacity, charged=charge_total,
                               **({"recall_window":recall_window} if recall_window else {})),event=event)

    def _events(self, consumer):
        old = self.j.get("cursor",consumer)
        index = old.data["through"] if old else 0
        for ident in tuple(self.j.order[index:]):
            e = self.j.events[ident]
            if e["kind"]!="workspace.broadcast":
                continue
            rows = []
            if e["epoch"]==self.j.epoch and self.cfg.broadcast:
                for item in self.j.detail(ident)["facts"]["added"]:
                    r = self.j.get("workspace",item)
                    if r and r.ref==ident and self.alive(r,item):
                        rows.append((item,r))
            yield ident, rows, e["seq"]

    def consume(self, name):
        """Deterministic association and prediction subscriptions with different cursors."""
        require(name in ("association","expectation"),"subscriber")
        j = self.j
        for ref,entries,ordinal in self._events(name):
            with j._mutex:
                before = j.get("cursor",name)
                if before and before.data["through"]>=ordinal:
                    continue
                updates, matched, changed = [], [], []
                if name=="association":
                    threads = j.items("thread")
                    for ident,r in entries:
                        data = r.data["content"]
                        if data["kind"] not in INTEREST or not self.alive(r,ident):
                            continue
                        words = candidates._terms(" ".join(concepts(data["data"])))
                        for tid,t in threads.items():
                            if tid in matched or len(matched)>=self.cfg.admitted:
                                continue
                            if t.data["state"] not in ("runnable","dormant"):
                                continue
                            plan = j.get("migration",tid)
                            if plan and plan.data["state"]=="prepared":
                                continue
                            terms = candidates._terms(" ".join([t.data["topic"] or "",*t.data["entities"]]))
                            if not words.intersection(terms):
                                continue
                            k = "link."+tid
                            prior = j.get("access",k)
                            updates.append(change("access",k,prior,dict(id=ident,ref=ref,through=ordinal,
                                                  priority=2,match=hashed(sorted(words & terms)))))
                            matched.append(tid)
                            if (t.data["state"]=="dormant" and not t.data["eligible_at"] and
                                    not t.data["waiting"]):
                                updates.append(change("thread",tid,t,dict(t.data,state="runnable",
                                              reason="linked_material",revision=t.version+1)))
                                changed.append(tid)
                else:
                    for ident,r in entries:
                        data = r.data["content"]
                        if data["kind"] not in ("forecast","prediction_error","coverage_gap"):
                            continue
                        k = "expect."+ident
                        old = j.get("access",k)
                        updates.append(change("access",k,old,dict(id=ident,ref=ref,through=ordinal,
                                      state="waiting" if data["kind"]=="forecast" else "revisit",
                                      due=data["data"].get("deadline"),until=r.data["until"],
                                      target=data["target"])))
                        matched.append(ident)
                updates.append(change("cursor",name,before,dict(through=ordinal)))
                j.emit("workspace.consumed", updates, [ref],
                       dict(consumer=name,matched=matched,resumed=changed))

    def deadlines(self):
        """A forecast can bring forward a bounded projection tick, never a model call."""
        if not self.cfg.broadcast:
            return []
        times = []
        for k,entry in self.j.items("access").items():
            x = entry.data
            if k.startswith("expect.") and x.get("due") and x["due"]>self.j.clock():
                row = self.j.get("workspace",x["id"])
                if row and row.ref==x["ref"] and self.alive(row,x["id"]):
                    times.append(x["due"])
        return times

    async def update(self, raw=None, *, reader=None):
        ref = await asyncio.to_thread(self.refresh, raw, reader=reader)
        for name in ("association","expectation"):
            if name not in self.tasks or self.tasks[name].done():
                if name in self.tasks:
                    self.tasks[name].result()
                self.tasks[name] = asyncio.create_task(asyncio.to_thread(self.consume,name))
        return ref

    async def drain(self):
        await asyncio.gather(*self.tasks.values())
        if self.tasks:
            await asyncio.gather(*(asyncio.to_thread(self.consume,n) for n in self.tasks))
