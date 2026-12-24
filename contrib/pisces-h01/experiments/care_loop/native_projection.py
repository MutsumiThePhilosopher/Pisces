"""Narrow, informed-test-only C01/C03 evidence binding to native H01 Journal.

No production adapters, source authorship guesses, arbitrary message parsing,
control extraction, state writes or actions. The synthetic test owner supplies
both its explicit typed bindings and the currently allowed native evidence
refs. Replaying the existing signed Journal is the only event authority.
"""
from dataclasses import asdict, dataclass
from math import isfinite

from pisces_h01.codec import canonical
from pisces_h01.continuity.grounded_motivation import observation
from pisces_h01.continuity.journal import replay

from ..care_cp0.contracts import Observation, Snapshot
from ..care_cp0.world import project
from .concerns import select_concerns

SOURCE = "synthetic.care-observation"
SCHEMA = "pisces.care.synthetic-observation/1"
MAX_BINDINGS = 128


@dataclass(frozen=True)
class TypedSample:
    """Explicitly approved synthetic test data, not model output."""
    subject: str
    scope: str
    key: str
    value: str | None
    valid_until: int | None = None
    confidence: float = 1.0


@dataclass(frozen=True)
class BoundSample:
    ref: str
    sample: TypedSample


@dataclass(frozen=True)
class NativeProjection:
    snapshot: Snapshot
    allowed_refs: frozenset[str]
    frontier: str


def _label(s):
    return type(s) is str and 0 < len(s) <= 160 and bool(s.strip())


def _time(n):
    return type(n) is int and n >= 0


def _validate(sample):
    if (type(sample) is not TypedSample
            or not all(map(_label, (sample.subject, sample.scope, sample.key)))
            or (sample.value is not None
                and (type(sample.value) is not str or len(sample.value) > 4096))
            or (sample.valid_until is not None and not _time(sample.valid_until))
            or (type(sample.confidence) not in (int, float)
                or not isfinite(sample.confidence) or not 0 <= sample.confidence <= 1)):
        raise ValueError("invalid host typed sample")


def encode_sample(sample):
    """Canonical wire text for this one trusted synthetic observer.

    There is no parser that turns arbitrary user text into a TypedSample. The
    host must independently provide the same explicitly approved record.
    """
    _validate(sample)
    return canonical(dict(schema=SCHEMA, sample=asdict(sample)))


def read_native_projection(control, *, bindings, subject, scope, thread, now,
                           allowed_refs, allowed_domains=frozenset({"synthetic"})):
    """Return a new C01 snapshot and a narrow currently authorized allowset.

    Rebuilds a verified Journal view for *each call*, not a caller-mutable
    cached dict. Validity is current at that completed replay; this does not
    make later actions atomic with it. A host must revalidate at the actual
    native execution boundary. Only informed_test fixtures are accepted.
    """
    if control.cfg["identity_scope"] != "informed_test":
        raise ValueError("native care adapter restricted to informed_test")
    if (not all(map(_label, (subject, scope, thread))) or not _time(now)
            or isinstance(allowed_refs, (str, bytes))
            or isinstance(allowed_domains, (str, bytes))):
        raise ValueError("invalid owner projection scope")
    allowed = frozenset(allowed_refs)
    domains = frozenset(allowed_domains)
    if not all(map(_label, allowed)):
        raise ValueError("invalid allowed refs")
    # No private/public/slack authorization even if caller supplies it; this
    # experimental interface admits only the synthetic domain.
    if not domains <= {"synthetic"}:
        raise ValueError("only synthetic domain permitted")
    bindings = tuple(bindings)
    if len(bindings) > MAX_BINDINGS:
        raise ValueError("too many host bindings")
    seen = {}
    for item in bindings:
        if type(item) is not BoundSample or not _label(item.ref):
            raise ValueError("invalid host binding")
        _validate(item.sample)
        if item.ref in seen and seen[item.ref] != item.sample:
            raise ValueError("conflicting typed bindings for one native ref")
        seen[item.ref] = item.sample

    verified = replay(control)
    # The thread must still exist and be in-scope. No wildcard access from a
    # different live thread or scoped view. Strictly narrow domain here.
    current_thread = verified.get("thread", thread)
    if (not current_thread or not set(current_thread.domains) <= domains):
        return NativeProjection(project((), subject=subject, scope=scope, now=now),
                                frozenset(), verified.frontier)
    accepted = []
    for ref, sample in seen.items():
        if (ref not in allowed or sample.subject != subject or sample.scope != scope):
            continue
        event = verified.events.get(ref)
        if (not event or event.get("kind") != "inbox.ingested"
                or event.get("mode") != "actual"
                or not set(event["domains"]) <= domains
                or event["ingested"] > now):
            continue
        # Native helper requires one exact current, covered, final observation
        # as the stream head. This rejects edited/deleted/partial/ambiguous
        # batches and explicitly excludes paired user DMs.
        live = observation(verified, ref, domains)
        if live is None:
            continue
        raw, parents = live
        if (raw["source"] != SOURCE or raw["domain"] != "synthetic"
                or tuple(raw["threads"]) != (thread,) or raw["refs"]
                or raw["effects"] or parents != {control.root}
                or raw["content"] != encode_sample(sample)):
            continue
        # Ingested time is visibility, not observer's asserted occurrence
        # time. Expired semantic values remain stale in C01 as before.
        at = event["ingested"]
        if sample.valid_until is not None and sample.valid_until <= at:
            continue
        item = Observation(ref, subject, scope, at, sample.key, sample.value,
                           valid_until=sample.valid_until,
                           source="observer", confidence=sample.confidence)
        accepted.append((event["seq"], item))
    events = tuple(item for _, item in sorted(accepted, key=lambda p:p[0]))
    # C01 rejects backdated availability instead of manufacturing a new time.
    snapshot = project(events, subject=subject, scope=scope, now=now)
    return NativeProjection(snapshot, frozenset(e.ref for e in snapshot.visible_events),
                            verified.frontier)


def select_with_native(control, *, bindings, subject, scope, thread, now,
                       allowed_refs, concerns, allowed_domains=frozenset({"synthetic"}),
                       other_candidates=(), other_allowed_refs=(),
                       wait_age=None, lane_age=None, slots=4, bytes_budget=4096):
    """Re-read the signed backing evidence before selecting an internal card.

    Only the verified typed allowset authorizes *care* cards. Other lanes are
    the host's existing inputs and have a separate already-verified allowset;
    those refs cannot grant permission to a care card. No external action.
    """
    native = read_native_projection(control, bindings=bindings, subject=subject,
                                    scope=scope, thread=thread, now=now,
                                    allowed_refs=allowed_refs,
                                    allowed_domains=allowed_domains)
    # Pre-filter concern cards against *care* projections, not the union.
    current = tuple(c for c in concerns
                    if c.subject == subject and c.scope == scope
                    and set(c.refs) <= native.allowed_refs)
    trusted_other = frozenset(other_allowed_refs)
    others = tuple(c for c in other_candidates
                   if set(c["refs"]) <= trusted_other
                   and c["kind"] != "care_concern"
                   and not c["id"].startswith("care:"))
    return native, select_concerns(current,
                                   allowed_refs=native.allowed_refs | trusted_other,
                                   other_candidates=others, wait_age=wait_age,
                                   lane_age=lane_age, slots=slots,
                                   bytes_budget=bytes_budget)
