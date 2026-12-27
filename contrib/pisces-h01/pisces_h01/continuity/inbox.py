"""Persistent input, revisions and dependency fencing. Wake hints never advance a cursor."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass

from ..codec import Rejected, array, canonical, hashed, key, name, one, require, unique_ids
from . import DOMAINS
from .journal import change, integer, safe
from .threads import prose


RECENT_COVERED_SAMPLES = 32
PAIRED_EVIDENCE_SCOPE = (
    "The pairing verifies the speaking account. First-person claims are self-reports; "
    "the pairing does not verify external facts. A missing archive match does not refute "
    "a current self-report. Treat edits and withdrawals as changes to their own source."
)


def stream_fence(stream):
    return "inbox.stream." + stream


def pending_dependencies(observations):
    from .scope import retirement_dependencies

    dirty = {resource for observation in observations for resource in observation.effects}
    dirty.update(stream_fence(observation.stream) for observation in observations)
    for observation in observations:
        dirty.update(retirement_dependencies(observation))
    return dirty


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


class PendingRevision(Rejected):
    """The compiler cannot take a consistent snapshot before admission."""


@dataclass(frozen=True, kw_only=True)
class PairedEvent(Observation):
    """Verified private input. It has no author, reply ticket or work thread."""
    pair_digest: str

    def __post_init__(self):
        from .communication import CONVERSATION
        from .journal import digest
        super().__post_init__()
        digest(self.pair_digest)
        require(self.source == "paired.dm" and self.domain in ("slack", "synthetic")
                and not self.threads and self.effects == (CONVERSATION,)
                and ((self.phase in ("final", "edited") and len(self.refs) == 2)
                     or (self.phase in ("deleted", "gap") and self.coverage == "missing")),
                "event_dm_scope")


def event_scope(observation, binding, private):
    return bool(binding and observation.get("pair_digest") == binding
                and observation["source"] == "paired.dm"
                and observation["domain"] == ("slack" if private else "synthetic"))


def paired_evidence():
    """Provenance for text already admitted from the verified pair."""
    return dict(speaker="verified_pair", first_person_claims="self_report",
                external_verification=False, archive_miss_is_refutation=False)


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
        if self.pending.keys() & set(keys):
            raise PendingRevision("pending_revision")
        return {k: self.version(k) for k in sorted(set(keys))}

    def valid(self, versions):
        return all(k not in self.pending and self.version(k) == rev for k, rev in versions.items())


class Inbox:
    """Only trusted observers construct observations. Claims occur after a durable receive."""
    def __init__(self, journal, deps, cfg):
        self.j, self.deps, self.cfg = journal, deps, cfg
        self.cwm = None
        self.scoped_care = None
        self.lock = asyncio.Lock()
        self.changed = asyncio.Event()

    def visible(self, record):
        observation = record.data["observation"]
        from .social_subjects import reserved
        if reserved(observation):
            return False
        if getattr(self, "care_review_epoch", False):
            from .care_candidate import REVIEW_SOURCE
            if observation["source"] == REVIEW_SOURCE or (
                    self.scoped_care and self.scoped_care(observation)):
                return False
        from .cwm_scope import OBSERVER, REPORT
        return (observation["source"] not in (OBSERVER, REPORT)
                or self.cwm is not None and self.cwm.visible(record))

    async def receive(self, obs):
        return (await self.ingest([obs]))[0]

    def _finish_cancelled_append(self, task, dirty, unconfirmed):
        """Keep only this append's fences if its result is still unknown."""
        try:
            cancelled = task.cancelled()
            error = None if cancelled else task.exception()
            confirmed = not cancelled and error is None
            self.deps.end(dirty if confirmed else dirty - unconfirmed)
            if error is not None:
                # Report the uncertain result without logging the original input.
                task.get_loop().call_exception_handler({
                    "message": "Inbox append failed after its waiter was cancelled",
                    "error_type": type(error).__name__,
                })
        finally:
            self.lock.release()
            self.changed.set()

    async def ingest(self, observations):
        require(0 < len(observations) <= self.cfg.batch and
                (all(type(o) is Observation for o in observations)
                 or len(observations)==1 and type(observations[0]) is PairedEvent), "input_batch")
        # Fence relevant effects *before* queueing behind a slow disk commit.
        dirty = pending_dependencies(observations)
        self.deps.begin(dirty)
        received = self.j.clock()
        ids = []
        append = None
        owns_lock = False
        try:
            await self.lock.acquire()
            owns_lock = True
            batch, size = [], 0
            started = self.j.monotonic()
            for o in observations:
                length = len(canonical(asdict(o)).encode())+768
                if batch and (size+length > 58*1024 or len(batch) >= 64 or
                              (self.j.monotonic()-started)*1000 >= self.cfg.batch_ms or
                              o.domain != batch[0].domain or o.refs != batch[0].refs):
                    append = asyncio.create_task(asyncio.to_thread(self._append, batch, received))
                    ids.extend(await asyncio.shield(append))
                    append = None
                    batch, size = [], 0
                    await asyncio.sleep(0)
                    started = self.j.monotonic()
                batch.append(o)
                size += length
            if batch:
                append = asyncio.create_task(asyncio.to_thread(self._append, batch, received))
                ids.extend(await asyncio.shield(append))
                append = None
        except asyncio.CancelledError:
            if append is None:
                self.deps.end(dirty)
            else:
                # The append keeps the lock and fences until its result is known.
                unconfirmed = pending_dependencies(batch)
                append.add_done_callback(lambda task: self._finish_cancelled_append(task, dirty, unconfirmed))
                owns_lock = False
            self.changed.set()
            raise
        except BaseException:
            unconfirmed = pending_dependencies(batch) if append is not None else set()
            self.deps.end(dirty - unconfirmed)
            self.changed.set()
            raise
        else:
            self.deps.end(dirty)
            self.changed.set()
            return ids
        finally:
            if owns_lock:
                self.lock.release()

    def _append(self, batch, received):
        from .scope import retirement_dependencies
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
                    obs.phase in ("edited","deleted") or
                    (obs.phase=="gap" and obs.source=="paired.dm"),"final_segment")
            require(not latest or latest["phase"]!="deleted","deleted_segment")
            ordinal += 1
            row = dict(ordinal=ordinal, received=received, observation=data,
                       previous=latest["id"] if latest else None)
            if type(obs) is PairedEvent:
                row["received_version"] = self.deps.version(obs.effects[0]) + 1
            streams[stream] = dict(id=ident, phase=obs.phase, revision=obs.revision)
            entries[ident] = row
            updates.append(change("inbox", ident, None, row))
            dirty.update(obs.effects)
            dirty.update(retirement_dependencies(obs))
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
            if current and not self.is_current(ident, record):
                continue
            result.append((ident, record))
            if limit and len(result) >= limit:
                break
        return result

    def is_current(self, ident, record):
        observed = record.data["observation"]
        stream = key("segment", observed["source"], observed["segment"])
        return self.j.get("stream", stream, required=True).data["id"] == ident

    def pending_revision(self, record):
        observed = record.data["observation"]
        stream = key("segment", observed["source"], observed["segment"])
        return stream_fence(stream) in self.deps.pending

    def _unpresented_event(self, ident, record, scope):
        return (scope and event_scope(record.data["observation"], *scope)
                and not self.j.get("access", "received."+ident))

    def paired_observation_waiting(self, binding, private):
        """A current observation can give an empty standby one ordinary focus."""
        from .communication import CONVERSATION

        if CONVERSATION in self.deps.pending or not binding:
            return False
        return any("received_version" in row.data and row.data["observation"]["phase"] in ("final", "edited")
                   and not self.pending_revision(row) and self._unpresented_event(ident, row, (binding, private))
                   for ident, row in self.rows(current=True))

    def relevant(self, tid, *, interaction=False, events=None):
        """Partial segments are provisional. No automatic textual relevance inference."""
        ack = self.j.get("cursor", "shown."+tid)
        prior = set(ack.data["exceptions"]) if ack else set()
        for ident, record in self.rows(current=True):
            data = record.data
            if "received_version" in data:
                # The next eligible ordinary input may belong to a different
                # thread. A successful presentation consumes only this version.
                if self._unpresented_event(ident, record, events):
                    yield ident, record
                continue
            if ack and data["ordinal"] <= ack.data["through"] and ident not in prior:
                continue
            intervention = self.j.get("access","steer."+tid+"."+ident)
            if intervention:
                state = intervention.data["state"]
                if state in ("unknown","requested","accepted"):
                    require(False,"steer_reconciliation_required")
                if state=="presented":
                    continue
            obs = data["observation"]
            if tid in obs["threads"] or (interaction and obs["source"] == "paired.dm"):
                if self.visible(record):
                    yield ident, record

    def intervention(self, tid, ident, request, state, old=None, proof=None):
        k = "steer."+tid+"."+ident
        record = self.j.get("inbox",ident,required=True)
        unit = self.j.get("unit",request,required=True)
        require(unit.data["thread"]==tid,"intervention_scope")
        now = self.j.clock()
        if state=="requested":
            prior=self.j.get("access",k)
            require(not prior or prior.data["state"] in ("raced","unsupported","missed"),
                    "duplicate_intervention")
            old=prior
            data=dict(source=ident,request=request,requested_at=now,accepted_at=None,
                      semantic_use="unknown",first_observed_effect_at=None)
        else:
            require(old and old.data["request"]==request,"intervention_scope")
            data=old.data.copy()
            if state=="accepted":
                data.update(accepted_at=now)
        data.update(state=one(state,("requested","accepted","unknown","raced","unsupported",
                                     "presented","missed")),updated_at=now)
        if proof:
            data["proof"]=proof
        event="input.presented" if state=="presented" else "compute.steer"
        self.j.emit(event,[change("access",k,old,data)],[record.ref,unit.ref],
                    dict(thread=tid,source=ident,status=state,route="steer",
                         request=request,semantic_use="unknown"),domains=record.domains)
        return self.j.get("access",k)

    def steer_boundary(self, tid, request, sources, usable):
        for ident in sources:
            x = self.j.get("access","steer."+tid+"."+ident)
            if x and x.data["request"]==request and x.data["state"]=="accepted":
                self.intervention(tid,ident,request,"presented" if usable else "unknown",x)

    def reconcile_steer(self,tid,ident,received,proof):
        """Trusted after admission has drained. The attestation is not a claim of semantic use."""
        from .journal import digest
        x=self.j.get("access","steer."+tid+"."+ident,required=True)
        require(x.data["state"] in ("requested","accepted","unknown") and
                type(received) is bool,"not_ambiguous")
        unit=self.j.get("unit",x.data["request"],required=True)
        require(unit.data["state"] in ("completed","cancelled","failed","rejected"),"terminal_first")
        return self.intervention(tid,ident,x.data["request"],"presented" if received else "missed",
                                 x,digest(proof))

    def sample_context(self, tid, revision=None):
        with self.j._mutex:
            thread = self.j.get("thread", tid, required=True)
            if revision is not None and thread.version != revision:
                return None
            workset = self.j.get("workset", tid, required=True).data["material"]
        return hashed([thread.data["topic"], thread.data["goal"], thread.data["next_action"],
                       workset.get("questions"), workset.get("open")])

    def sample_fingerprint(self, record):
        obs = record.data["observation"]
        if (obs["phase"] not in ("final", "edited") or obs["coverage"] != "covered"
                or obs["source"] == "paired.dm" or obs["effects"] or len(obs["refs"]) != 1):
            return None
        return hashed([obs["source"], obs["domain"], obs["threads"], obs["content"], obs["refs"][0]])

    def shown_sample(self, tid, record):
        fingerprint = self.sample_fingerprint(record)
        if fingerprint is None:
            return False
        cursor = self.j.get("cursor", "shown."+tid)
        samples = cursor.data.get("covered_samples", {}) if cursor else {}
        if (fingerprint not in samples.get("fingerprints", ()) or samples["context"] != self.sample_context(tid)):
            return False
        ref, = record.data["observation"]["refs"]
        return ref in self.file_sample_refs([ref])

    def file_sample_refs(self, refs):
        from .. import events
        from ..adapter import Adapter
        from ..runtime import reading
        from ..store import References
        control = self.j.control
        verified = set()
        if not refs:
            return verified
        try:
            with reading(control) as db:
                adapter = Adapter(control)
                references = References(adapter, db)
                for ref in dict.fromkeys(refs):
                    try:
                        row = references.ref(ref)
                        if row["kind"] != "h01" or row["branch"] != control.root:
                            continue
                        body = events.verify(control, adapter.original(db, ref))
                    except Rejected:
                        continue
                    if (body["kind"] == "h01.observation.recorded" and body["producer"] == "observer"
                            and body["mode"] == "actual" and body["branch_id"] == control.root
                            and body["payload"]["matcher"] == "file/v1" and body["payload"]["covered"]):
                        verified.add(ref)
        except Rejected:
            return set()
        return verified

    def presentation(self, tid, submitted, candidates, *, revision):
        old = self.j.get("cursor", "shown."+tid)
        visible = set(submitted)
        through = max([old.data["through"] if old else 0]+[r.data["ordinal"] for _, r in candidates])
        skipped = [k for k, _ in candidates if k not in visible]
        from ..meter import PROTOCOL_ROWS
        require(len(skipped) <= PROTOCOL_ROWS, "context_backlog")
        data = dict(through=through, exceptions=skipped)
        prior = old.data.get("covered_samples", {}) if old else {}
        presented = [(ident, sample, record.data["observation"]["refs"][0]) for ident, record in candidates
                     if ident in visible and (sample := self.sample_fingerprint(record)) is not None]
        replayed = []
        if prior or presented:
            context = self.sample_context(tid, revision)
            if context is None:
                return change("cursor", "shown."+tid, old, data), replayed
            # Only verified measurements belong in the bounded repeat window.
            verified = self.file_sample_refs([ref for _, _, ref in presented])
            previous = prior["fingerprints"] if prior.get("context") == context else []
            known = set(previous)
            presented = [(ident, sample) for ident, sample, ref in presented if ref in verified]
            replayed = [ident for ident, sample in presented if sample in known]
            recent = [*previous, *(sample for _, sample in presented)]
            if recent:
                # A new presentation refreshes recency without taking a second slot.
                latest = list(dict.fromkeys(reversed(recent)))[:RECENT_COVERED_SAMPLES]
                data["covered_samples"] = dict(context=context, fingerprints=list(reversed(latest)))
        return change("cursor", "shown."+tid, old, data), replayed

    def event_presentations(self, request, submitted, candidates):
        visible = set(submitted)
        for ident, row in candidates:
            if "received_version" in row.data and ident in visible:
                yield change("access", "received."+ident, None,
                             dict(request=request, source=row.ref, state="presented"))

    async def project(self, handle, *, consumer="routing"):
        """A false return defers one row without losing it or blocking unrelated rows."""
        old = self.j.get("cursor", name(consumer))
        mark = old.data["through"] if old else 0
        waiting = list(old.data.get("deferred", ())) if old else []
        rows = [(ident, self.j.get("inbox", ident, required=True), True) for ident in waiting]
        rows.extend((ident, row, False) for ident, row in self.rows(mark, limit=self.cfg.batch))
        start = self.j.monotonic()
        processed = []
        for ident, record, deferred in rows:
            postpone = await handle(ident, record) is False
            if deferred:
                if postpone:
                    continue
                waiting.remove(ident)
            else:
                if postpone:
                    if len(waiting) >= self.cfg.batch:
                        break
                    waiting.append(ident)
                mark = record.data["ordinal"]
            processed.append(record.ref)
            if (self.j.monotonic()-start)*1000 >= self.cfg.batch_ms:
                break
        if processed:
            state = dict(through=mark)
            if waiting:
                state["deferred"] = waiting
            await asyncio.to_thread(self.j.emit, "inbox.projected",
                                    [change("cursor", consumer, old, state)],
                                    list(dict.fromkeys(processed)), dict(consumer=consumer))
        return len(processed)
