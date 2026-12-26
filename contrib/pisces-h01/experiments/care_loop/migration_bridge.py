"""Pack existing, explicitly reviewed Care bootstrap output for local migration."""
from collections import defaultdict
from dataclasses import asdict

from pisces_h01.codec import Rejected, canonical, require
from pisces_h01.continuity.personal_migration import Archive, HistoricalClaim, SCHEMA


def pack(combined, *, identity, mapping, source_times=None, source_origins=None,
         require_source_times=False):
    """Reuse bootstrapped claims and their original reviewed source locators.

    mapping binds a reviewed field to a topic and native field. Legacy receipts
    without source time need the original time from the already approved host.
    For real cutovers require_source_times replaces nominal export wall times
    with verified epoch seconds. source_origins coalesces known cross-export copies.
    No archive scanning, semantic extraction, or interpretation of raw dialogue.
    """
    snapshot = combined["snapshot"]
    lineage = combined["lineage"]
    records, by_event, next_revision = [], {}, defaultdict(int)
    selected = [e for e in snapshot.visible_events if e.key in mapping]
    for event in selected:
        where = lineage[event.ref]
        message = where["message_ref"]
        occurred = (source_times or {}).get(message)
        if occurred is None and not require_source_times:
            occurred = where.get("occurred_at")
        require(type(occurred) is int and occurred <= event.at, "archive_original_time")
        if event.target_ref:
            previous = by_event.get(event.target_ref)
            if previous is None:
                raise Rejected("archive_revision_source")
            source, handle, revision = previous
            require(next_revision[(source, handle)] == revision, "archive_revision_branch")
        else:
            source, handle = where["source_id"], event.ref
        topic, field = mapping[event.key]
        next_revision[(source, handle)] += 1
        revision = next_revision[(source, handle)]
        kind = "self_report" if event.source == "user" else "inference"
        if event.value is None:
            kind = "withdrawn" if event.kind == "retract" else "unknown"
        origin = (source_origins or {}).get(message, message)
        record = HistoricalClaim(source, handle, origin, revision,
                                 revision - 1 if revision > 1 else None, topic, field, kind,
                                 occurred * 1000, event.at * 1000,
                                 event.valid_until * 1000 if event.valid_until is not None else None,
                                 0. if kind == "withdrawn" else event.confidence, event.value)
        records.append(record)
        by_event[event.ref] = (source, handle, revision)
    raw = canonical(dict(schema=SCHEMA, identity=identity, subject=snapshot.subject, scope=snapshot.scope,
                         as_of=snapshot.now * 1000, records=[asdict(r) for r in records])).encode()
    Archive.decode(raw)
    return raw
