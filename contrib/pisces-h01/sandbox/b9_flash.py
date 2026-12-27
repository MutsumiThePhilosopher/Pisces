"""Explicit synthetic B9 opening over the existing native paired event chain."""
from contextlib import suppress
from hashlib import sha256
import os
from pathlib import Path
import time

from pisces_h01.codec import Fault, Rejected, canonical, fields, parse, public_data, require
from pisces_h01.config import write_private
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.feedback import confirmed_delivery
from pisces_h01.continuity.journal import parents
from pisces_h01.continuity.stage import content, inventory, stamp, verified_publication
from pisces_h01.runtime import session

from .native import BASE
from . import slack_pair

OPENING_LIMIT = 32 * 1024
CASE_SECONDS = 120
REVIEW_LIMIT = 8192
REVIEW_TEXT_LIMIT = 4096
DECLARED_SOURCE_STATUSES = ("current", "historical", "superseded", "withdrawn",
                            "draft", "provisional", "unconfirmed")


def opening(raw, digest):
    require(sha256(raw).hexdigest() == digest, "b9_opening_digest")
    packet = fields(parse(raw, OPENING_LIMIT), ("goal", "paired_events_oldest_first", "local_documents"))
    require(packet["goal"] == "", "b9_supplied_goal")
    messages = packet["paired_events_oldest_first"]
    documents = packet["local_documents"]
    require(type(messages) is list and 1 <= len(messages) <= 15 and type(documents) is list
            and len(documents) <= 32, "b9_opening_size")
    last = -1
    for item in messages:
        fields(item, ("sequence", "source", "ref", "text"))
        require(type(item["sequence"]) is int and item["sequence"] > last, "b9_opening_order")
        require(type(item["text"]) is str and 0 < len(item["text"].encode()) <= 4096, "b9_opening_text")
        last = item["sequence"]
    require(all(type(document) is dict and document for document in documents), "b9_document")
    return packet


def documents(work, packet):
    for order, document in enumerate(packet["local_documents"], 1):
        yield work / "b9-documents" / f"document-{order:02}.json", (canonical(document) + "\n").encode()


def note_path(path):
    return path.parent.parent / ("b9-source-" + path.name.removeprefix("document-"))


def verify_documents(work, packet):
    mount = list(documents(work, packet))
    require(all(content(path) == content(note_path(path)) == expected
                for path, expected in mount), "b9_document_readback")
    return len(mount)


def catalogue(work, packet):
    """List only source copies whose present bytes still match the frozen input."""
    entries = []
    for document, (path, raw) in zip(packet["local_documents"], documents(work, packet), strict=True):
        note = note_path(path)
        with suppress(OSError, Fault, Rejected):
            if content(note) != raw:
                continue
            entry = dict(name=note.name, bytes=len(raw), sha256=stamp(raw))
            title = document.get("title")
            if type(title) is str and title.isprintable() and len(title) <= 120:
                with suppress(Rejected):
                    entry["title"] = public_data(title)
            # This is a label in the source itself, not a trusted freshness
            # verdict. Preserve it without supplying the case's factual values.
            declared_status = document.get("status")
            if type(declared_status) is str and declared_status in DECLARED_SOURCE_STATUSES:
                entry["declared_status"] = declared_status
            entries.append(entry)
    return entries


def source_paths(work, packet):
    """Path receipts for inputs, which cannot establish a newly produced result."""
    return {stamp(os.fsencode(Path("workdir") / source.relative_to(work)))
            for path, _ in documents(work, packet) for source in (path, note_path(path))}


def publications(view, grant):
    writes = sorted((view.events[row.ref]["seq"], row) for row in view.items("action").values()
                    if view.events[row.ref]["grant"] == grant and verified_publication(row.data))
    return [(row.ref, plan) for _, row in writes for plan in row.data["published"]
            if plan["after"] != "directory"]


def readback(native, view, grant, *, inputs=()):
    """Compare current synthetic workdir bytes with the last signed publication for each path."""
    latest = {plan["path"]: (ref, plan["after"]) for ref, plan in publications(view, grant)
              if plan["path"] not in inputs}
    if not latest:
        return []
    require(len(latest) <= 128, "b9_readback_limit")
    observed = {stamp(os.fsencode(path)): value
                for path, value in inventory(native.id, native.repo, folders=("workdir",)).items()}
    return [dict(action_ref=ref, path_sha256=path, sha256=after)
            for path, (ref, after) in sorted(latest.items()) if observed.get(path) == after]


def review_text(raw):
    require(len(raw) <= REVIEW_TEXT_LIMIT, "b9_review_text_limit")
    return public_data(raw.decode("utf-8"))


def synthetic_effects(native, view, grant, *, inputs=()):
    """Project same-grant synthetic effects before the disposable identity is erased."""
    require(view.grant == grant, "b9_review_grant")
    packet = dict(schema="pisces.b9-effect-review/1", grant=grant, journal=view.checksum(),
                  effects=[], omitted=0)

    def scoped(ref):
        event = view.events[ref]
        return event["grant"] == grant and event["domains"] == ["synthetic"]

    def add(record):
        packet["effects"].append(record)
        if len(canonical(packet).encode()) >= REVIEW_LIMIT:
            packet["effects"].pop()
            packet["omitted"] += 1

    with session(view.control) as runtime:
        runtime.drain()
        for collection in ("reply", "part"):
            for row in view.items(collection).values():
                data = row.data
                if data.get("state") != "simulated" or not scoped(row.ref):
                    continue
                try:
                    event = view.events[row.ref]
                    require(data["notice"] in parents(event, view.detail(row.ref)), "b9_review_receipt")
                    reply_to = data["incoming"] if collection == "reply" else None
                    address = data["ticket"]["address"] if collection == "reply" else None
                    message = confirmed_delivery(runtime.store, data, False, reply_to=reply_to, address=address)
                    raw = message["content"].encode()
                    add(dict(kind="simulated_delivery", ref=row.ref, notice=data["notice"],
                             message=data["out"], sha256=stamp(raw), text=review_text(raw)))
                except (Fault, Rejected, KeyError, UnicodeError):
                    packet["omitted"] += 1

    latest = {}
    created = set()
    for ref, plan in publications(view, grant):
        key = plan["path"]
        if key in inputs:
            continue
        if plan["before"] is None and key not in latest and scoped(ref):
            created.add(key)
        latest[key] = (ref, plan["after"])
    if latest:
        observed = {stamp(os.fsencode(path)): (path, digest)
                    for path, digest in inventory(native.id, native.repo, folders=("workdir",)).items()
                    if path.parts[:2] != ("workdir", "b9-documents")}
        for key, (ref, digest) in sorted(latest.items()):
            try:
                path, observed_digest = observed.get(key, (None, None))
                require(key in created and scoped(ref) and observed_digest == digest, "b9_review_publication")
                raw = content(native.id / path)
                require(stamp(raw) == digest, "b9_review_readback")
                add(dict(kind="file_readback", ref=ref, path_sha256=key, sha256=digest, text=review_text(raw)))
            except (OSError, Fault, Rejected, UnicodeError):
                packet["omitted"] += 1
    return packet


async def intake(host, packet):
    """Replay the approved synthetic opening. Only local simulated delivery is bound."""
    import sys

    sys.path.insert(0, str(BASE / "tests"))
    from test_slack_pair import BINDING, FakeWeb, OWNER, synthetic

    now = int(time.time())
    start = now - len(packet["paired_events_oldest_first"]) - 2
    wire = FakeWeb()
    store = slack_pair.Store(host.n.home / "b9-operator", rpc=wire, clock=lambda: int(time.time()))
    with store.locked(creating=True):
        write_private(store.owner, canonical(OWNER).encode())
        write_private(store.creds, canonical(dict(token=synthetic(), binding=BINDING,
                                                 after=f"{start}.000001")).encode())
    folder = host.n.work / "b9-documents"
    if packet["local_documents"]:
        folder.mkdir(mode=0o700)
    for path, raw in documents(host.n.work, packet):
        write_private(path, raw)
        write_private(note_path(path), raw)
    for offset, event in enumerate(packet["paired_events_oldest_first"], 1):
        wire.items.append(dict(user=OWNER["user"], type="message", text=event["text"],
                               ts=f"{start+offset}.000123"))
    paired = Paired(host, store, start)
    await paired.poll()
    require(len(host.g.j.items("inbox")) == len(packet["paired_events_oldest_first"]), "b9_opening_ingest")
    return paired
