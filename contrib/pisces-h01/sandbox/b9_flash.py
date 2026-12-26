"""Explicit synthetic B9 opening over the existing native paired event chain."""
from hashlib import sha256
import os
import time

from pisces_h01.codec import canonical, fields, parse, require
from pisces_h01.config import write_private
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.stage import content, inventory, stamp, verified_publication

from .native import BASE
from . import slack_pair

OPENING_LIMIT = 32 * 1024
CASE_SECONDS = 120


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


def verify_documents(work, packet):
    mount = list(documents(work, packet))
    require(all(content(path) == expected for path, expected in mount), "b9_document_readback")
    return len(mount)


def readback(native, view, grant):
    """Compare current synthetic workdir bytes with the last signed publication for each path."""
    writes = sorted((view.events[row.ref]["seq"], row) for row in view.items("action").values()
                    if view.events[row.ref]["grant"] == grant and verified_publication(row.data))
    latest = {plan["path"]: (row.ref, plan["after"]) for _, row in writes for plan in row.data["published"]
              if plan["after"] != "directory"}
    if not latest:
        return []
    require(len(latest) <= 128, "b9_readback_limit")
    observed = {stamp(os.fsencode(path)): value
                for path, value in inventory(native.id, native.repo, folders=("workdir",)).items()}
    return [dict(action_ref=ref, path_sha256=path, sha256=after)
            for path, (ref, after) in sorted(latest.items()) if observed.get(path) == after]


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
    for offset, event in enumerate(packet["paired_events_oldest_first"], 1):
        wire.items.append(dict(user=OWNER["user"], type="message", text=event["text"],
                               ts=f"{start+offset}.000123"))
    paired = Paired(host, store, start)
    await paired.poll()
    require(len(host.g.j.items("inbox")) == len(packet["paired_events_oldest_first"]), "b9_opening_ingest")
    return paired
