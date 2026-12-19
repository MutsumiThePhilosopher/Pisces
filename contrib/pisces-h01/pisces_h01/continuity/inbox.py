"""Persistent input, revisions and dependency fencing. Wake hints never advance a cursor."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass

from ..codec import array, canonical, key, name, one, require, unique_ids
from . import DOMAINS
from .journal import change, integer, safe
from .threads import prose


@dataclass(frozen=True)
class Observation:
    source: str
    segment: str
    revision: int
    occurred: int
    content: str
    domain: str
    phase: str = "final"
    coverage: str = "sample"
    effects: tuple = ()
    threads: tuple = ()
    refs: tuple = ()
    uncertainty_ms: int | None = None

    def __post_init__(self):
        name(self.source)
        name(self.segment)
        integer(self.revision, 1)
        integer(self.occurred)
        if self.uncertainty_ms is not None:
            integer(self.uncertainty_ms)
        one(self.phase, ("partial", "final", "edited", "deleted", "gap"))
        one(self.coverage, ("sample", "covered", "missing", "provisional"))
        one(self.domain, DOMAINS)
        prose(self.content, 8192)
        unique_ids(list(self.refs), 16)
        unique_ids(list(self.threads), 16)
        for resource in array(list(self.effects), 32):
            name(resource, 160)

    @property
    def id(self):
        return key("input", self.source, self.segment, self.revision)

    @property
    def stream(self):
        return key("segment", self.source, self.segment)


class Dependencies:
    """Use durable version clocks plus a pending-write fence before any I/O."""
    def __init__(self, journal):
        self.j = journal
        self.pending = {}

    def begin(self, keys):
        for k in set(keys):
            self.pending[k] = self.pending.get(k, 0)+1

    def end(self, keys):
        for k in set(keys):
            if self.pending[k] == 1:
                del self.pending[k]
            else:
                self.pending[k] -= 1

    def version(self, resource):
        x = self.j.get("dependency", name(resource, 160))
        return x.version if x else 0

    def snapshot(self, keys):
        require(not self.pending.keys() & set(keys), "pending_revision")
        return {k: self.version(k) for k in sorted(set(keys))}

    def valid(self, versions):
        return all(k not in self.pending and self.version(k) == rev for k, rev in versions.items())


class Inbox:
    """Only trusted observers construct observations. Claims occur after a durable receive."""
    def __init__(self, journal, deps, cfg):
        self.j, self.deps, self.cfg = journal, deps, cfg
        self.lock = asyncio.Lock()
        self.changed = asyncio.Event()

    async def receive(self, obs):
        return (await self.ingest([obs]))[0]

    async def ingest(self, observations):
        require(0 < len(observations) <= self.cfg.batch and
                all(type(o) is Observation for o in observations), "input_batch")
        # Fence relevant effects *before* queueing behind a slow disk commit.
        dirty = {k for o in observations for k in o.effects}
        self.deps.begin(dirty)
        received = self.j.clock()
        ids = []
        async with self.lock:
            try:
                batch, size = [], 0
                started = self.j.monotonic()
                for o in observations:
                    length = len(canonical(asdict(o)).encode())+768
                    if batch and (size+length > 58*1024 or len(batch) >= 64 or
                                  (self.j.monotonic()-started)*1000 >= self.cfg.batch_ms or
                                  o.domain != batch[0].domain or o.refs != batch[0].refs):
                        ids.extend(await asyncio.to_thread(self._append, batch, received))
                        batch, size = [], 0
                        await asyncio.sleep(0)
                        started = self.j.monotonic()
                    batch.append(o)
                    size += length
                if batch:
                    ids.extend(await asyncio.to_thread(self._append, batch, received))
            except BaseException:
                # An interrupted append is uncertain. Never clear the fence by assuming no write.
                self.changed.set()
                raise
            else:
                self.deps.end(dirty)
                self.changed.set()
                return ids

    def _append(self, batch, received):
        ids, updates, streams, dirty, entries = [], [], {}, set(), {}
        cursor = self.j.get("cursor", "inbox")
        ordinal = cursor.data["watermark"] if cursor else 0
        for obs in batch:
            data = safe(asdict(obs))
            ident = obs.id
            ids.append(ident)
            old = self.j.get("inbox", ident)
            if old or ident in entries:
                original = old.data if old else entries[ident]
                require(original["observation"] == data, "segment_conflict")
                continue
            stream = obs.stream
            head = self.j.get("stream", stream)
            latest = streams.get(stream, head.data if head else None)
            require(not latest or obs.revision > latest["revision"], "segment_regression")
            require(not latest or latest["phase"] == "partial" or
                    obs.phase in ("edited", "deleted"), "final_segment")
            ordinal += 1
            row = dict(ordinal=ordinal, received=received, observation=data,
                       previous=latest["id"] if latest else None)
            streams[stream] = dict(id=ident, phase=obs.phase, revision=obs.revision)
            entries[ident] = row
            updates.append(change("inbox", ident, None, row))
            dirty.update(obs.effects)
        if updates:
            for stream, data in streams.items():
                updates.append(change("stream", stream, self.j.get("stream", stream), data))
            for resource in dirty:
                updates.append(change("dependency", resource, self.j.get("dependency", resource),
                                      dict(watermark=ordinal)))
            updates.append(change("cursor", "inbox", cursor, dict(watermark=ordinal)))
            self.j.emit("inbox.ingested", updates, batch[0].refs,
                        dict(first=ordinal-len(entries)+1, last=ordinal, received=received),
                        domains=[batch[0].domain], occurred=min(o.occurred for o in batch))
        return ids

    def rows(self, after=0, *, limit=None, current=False):
        ordered = sorted(self.j.items("inbox").items(), key=lambda x: x[1].data["ordinal"])
        result = []
        for ident, record in ordered:
            if record.data["ordinal"] <= after:
                continue
            if current:
                o = record.data["observation"]
                k = key("segment", o["source"], o["segment"])
                if self.j.get("stream", k, required=True).data["id"] != ident:
                    continue
            result.append((ident, record))
            if limit and len(result) >= limit:
                break
        return result

    def relevant(self, tid, *, interaction=False):
        """Partial segments are provisional. No automatic textual relevance inference."""
        ack = self.j.get("cursor", "shown."+tid)
        prior = set(ack.data["exceptions"]) if ack else set()
        for ident, record in self.rows(current=True):
            data = record.data
            if ack and data["ordinal"] <= ack.data["through"] and ident not in prior:
                continue
            obs = data["observation"]
            if tid in obs["threads"] or (interaction and obs["source"] == "paired.dm"):
                yield ident, record

    def presentation(self, tid, submitted, candidates):
        old = self.j.get("cursor", "shown."+tid)
        visible = set(submitted)
        through = max([old.data["through"] if old else 0]+[r.data["ordinal"] for _, r in candidates])
        skipped = [k for k, _ in candidates if k not in visible]
        require(len(skipped) <= 256, "context_backlog")
        return change("cursor", "shown."+tid, old, dict(through=through, exceptions=skipped))

    async def project(self, handle, *, consumer="routing"):
        """Cursor moves only after idempotent processing. Yield to control after bounded work."""
        old = self.j.get("cursor", name(consumer))
        mark = old.data["through"] if old else 0
        rows = self.rows(mark, limit=self.cfg.batch)
        start = self.j.monotonic()
        processed = []
        for ident, record in rows:
            await handle(ident, record)
            mark = record.data["ordinal"]
            processed.append(record.ref)
            if (self.j.monotonic()-start)*1000 >= self.cfg.batch_ms:
                break
        if processed:
            await asyncio.to_thread(self.j.emit, "inbox.projected",
                                    [change("cursor", consumer, old, dict(through=mark))],
                                    list(dict.fromkeys(processed)), dict(consumer=consumer))
        return len(processed)
