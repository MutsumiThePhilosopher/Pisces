"""Isolated local source-bound personal bootstrap; no semantic extractor or action grant.

The caller supplies an authenticated, explicitly scoped archive selection and
human/host-reviewed minimum claims. This module never reads a file itself,
calls a service, emits raw dialogue, or installs a production identity.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import csv
import io
import json

from .chat_ingest import Grant, ReviewedExtract, admit, projection, source_ref
from ..care_cp0.world import project

HEADERS = ("对话名", "时间", "顺序", "角色", "文本内容")
MAX_BYTES = 64 * 1024 * 1024

def digest(data):
    return sha256(data).hexdigest()

def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def utc(text):
    # The caller must explicitly choose a time interpretation when converting
    # a raw export. Here the accepted contract is UTC (or nominal-UTC replay).
    if not isinstance(text, str) or not text.endswith("Z"):
        raise ValueError("canonical UTC/nominal-UTC timestamp required")
    stamp = datetime.fromisoformat(text[:-1] + "+00:00")
    if stamp.tzinfo != timezone.utc or stamp.microsecond or stamp.isoformat(timespec="seconds").replace("+00:00", "Z") != text:
        raise ValueError("noncanonical time")
    return int(stamp.timestamp())

@dataclass(frozen=True)
class ArchiveSelection:
    consent_id: str
    source_id: str
    owner_id: str
    scope: str
    sha256: str
    rows: frozenset[int]                    # record ordinal, first data row is 2
    allowed_keys: frozenset[str]
    start: str
    end: str
    owner_role: str = "user"
    nominal_utc: bool = False              # explicit historical replay, never a real clock claim
    revoked: bool = False

@dataclass(frozen=True)
class Review:
    review_id: str
    row: int
    key: str
    value: str
    reviewed_at: str
    valid_until: str
    target_review_id: str | None = None    # verified explicit owner revision, possibly across sources

@dataclass(frozen=True)
class SourceResult:
    events: tuple
    source_id: str
    lineage: dict
    revisions: dict
    source_sha256: str

def load_source(raw: bytes, selection: ArchiveSelection, reviews: tuple[Review, ...],
                *, cutoff: str) -> SourceResult:
    """Use selected owner statements only. CSV wall times require explicit nominal replay.
    Raw content is confined to local in-memory admission; not returned in SourceResult.
    """
    g = selection
    utc(cutoff); utc(g.start); utc(g.end)
    if not g.nominal_utc:
        raise ValueError("export time zone not verified; explicit nominal replay required")
    if type(raw) is not bytes or len(raw) > MAX_BYTES or digest(raw) != g.sha256:
        raise ValueError("archive hash/size mismatch")
    if type(g.rows) is not frozenset or any(type(x) is not int or x < 2 for x in g.rows):
        raise ValueError("row allowlist required")
    if not g.owner_id or not g.scope or not g.source_id or not g.consent_id:
        raise ValueError("explicit scope and owner binding required")
    if g.revoked:
        return SourceResult((), g.source_id, {}, {}, g.sha256)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != HEADERS:
        raise ValueError("unexpected CSV layout")
    selected = {}
    for n, row in enumerate(reader, 2):
        if n not in g.rows:
            continue
        if None in row or any(row[k] is None for k in HEADERS):
            raise ValueError("malformed selected row")
        if row["角色"] != g.owner_role:
            raise ValueError("selected row is not the bound owner role")
        t = row["时间"].replace(" ", "T") + "Z"
        if not utc(g.start) <= utc(t) <= min(utc(cutoff), utc(g.end)):
            raise ValueError("selected row outside approved historical cutoff")
        conv = digest(row["对话名"].encode())[:24]
        msg = f"{g.sha256[:20]}:row:{n}"
        ref = source_ref(g.source_id, conv, msg)
        selected[n] = (ref, dict(corpus=g.source_id, conversation=conv, message_id=msg,
            speaker_id=g.owner_id, role="owner", sent_at=t, available_at=t,
            scope=g.scope, text=row["文本内容"]))
    if set(selected) != set(g.rows):
        raise ValueError("selected row absent")
    review_ids = set()
    extracts, revs = [], {}
    for r in reviews:
        if r.review_id in review_ids or r.row not in selected or r.key not in g.allowed_keys:
            raise ValueError("duplicate or unapproved review")
        if utc(r.reviewed_at) > utc(cutoff):
            raise ValueError("future review")
        review_ids.add(r.review_id)
        ref, _ = selected[r.row]
        extracts.append(ReviewedExtract(r.review_id, ref, "host-review-" + r.review_id,
            r.reviewed_at, r.key, r.value, "owner_report", r.valid_until))
        revs[r.review_id] = r.target_review_id
    bundle = b"\n".join(canon(row) for _, row in selected.values())
    refs = frozenset(ref for ref, _ in selected.values())
    grant = Grant(g.consent_id, g.source_id, digest(bundle), g.owner_id, g.scope,
        refs, g.start, g.end, reviewed_refs=refs, raw_refs=frozenset(),
        allowed_fields=g.allowed_keys)
    admitted = admit(bundle, grant)
    snap, provenance = projection(admitted, extracts, as_of=cutoff)
    if admitted.view(cutoff)[1]:
        raise ValueError("raw material in cognition view")
    # Bind each reviewed extract's event to the specific original row & archive hash.
    by_review = {r.review_id: r for r in reviews}
    line = {}
    for event_ref, p in provenance.items():
        rid = p["review_ref"].removeprefix("host-review-")
        line[event_ref] = dict(source_id=g.source_id, archive_sha256=g.sha256,
            row=by_review[rid].row, message_ref=p["message_ref"], review_id=rid,
            occurred_at=utc(selected[by_review[rid].row][1]["sent_at"]))
    return SourceResult(snap.visible_events, g.source_id, line, revs, g.sha256)

def combine(sources: tuple[SourceResult, ...], *, owner_id: str, scope: str, as_of: str,
            blocked_review_ids: frozenset[str] = frozenset()):
    """Combine authorized source events, without silently resurrecting superseded claims.

    Caller provides IDs of withdrawn reviews, even when that source is no longer
    loaded. Incomplete cross-source revision dependencies hold the affected key.
    Does not authorize any present action or assert a current goal from history.
    """
    t = utc(as_of)
    lineage, byid, revs, held = {}, {}, {}, set()
    for src in sources:
        for e in src.events:
            if e.subject != owner_id or e.scope != scope or e.ref not in src.lineage:
                raise ValueError("cross-owner/scope evidence")
            if e.at > t:
                continue  # future reviews cannot affect this historical projection
            p = src.lineage[e.ref]
            rid = p["review_id"]
            if rid in byid or e.ref in lineage:
                raise ValueError("duplicate review/event ID")
            byid[rid] = e; lineage[e.ref] = p; revs[rid] = src.revisions[rid]
    for rid, target in revs.items():
        if target is not None:
            if target not in byid or target in blocked_review_ids or rid in blocked_review_ids:
                held.add(byid[rid].key)
                if target in byid:
                    held.add(byid[target].key)
            elif byid[target].key != byid[rid].key or byid[target].at >= byid[rid].at:
                raise ValueError("revision must explicitly bind earlier same-key evidence")
    # If a withdrawn review is absent, the caller must retain dependency metadata
    # at the trusted source/authority boundary; unknown withdrawal cannot be
    # mapped to a key by this disposable projection.
    for rid in blocked_review_ids:
        if rid in byid: held.add(byid[rid].key)
    events = []
    for rid, e in byid.items():
        if e.key in held or rid in blocked_review_ids or e.at > t:
            continue
        target = revs[rid]
        if target is not None:
            e = replace(e, kind="revise", target_ref=byid[target].ref)
        events.append(e)
    events.sort(key=lambda e: (e.at, e.ref))
    snapshot = project(events, subject=owner_id, scope=scope, now=t)
    return {"snapshot": snapshot, "lineage": {e.ref: lineage[e.ref] for e in snapshot.visible_events},
            "held_keys": tuple(sorted(held)), "current_goal": "unknown", "action_authorized": False}
