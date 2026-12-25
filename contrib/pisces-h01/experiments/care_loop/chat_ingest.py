"""Local chat archive admission + reviewed typed extraction, never semantic inference.

Research-only. The host must establish authentic owner consent and message-speaker
mapping *before* constructing a Grant. No real archive access, filesystem reads,
network, model call, external actions or second durable fact source occur here.
Caller memory is not an OS isolation boundary: keep source admission in a trusted
host and only pass the resulting projection to cognition.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json

from ..care_cp0.contracts import Observation
from ..care_cp0.world import project

ROLES=frozenset(('owner','assistant','third_party'))
_FIELDS=frozenset(('corpus','conversation','message_id','speaker_id','role','sent_at','available_at','scope','text'))
MAX_BYTES=20*1024*1024
MAX_MESSAGES=100_000
MAX_TEXT=256_000


def _label(x):
    return type(x) is str and 0<len(x)<=160 and bool(x.strip()) and not any(ord(c)<32 for c in x)


def _utc(s):
    if type(s) is not str or not s.endswith('Z'):
        raise ValueError('UTC timestamp required')
    try:d=datetime.fromisoformat(s[:-1]+'+00:00')
    except ValueError as exc:raise ValueError('invalid UTC timestamp') from exc
    if d.tzinfo!=timezone.utc or d.microsecond or d.isoformat(timespec='seconds').replace('+00:00','Z')!=s:
        raise ValueError('canonical second-resolution UTC required')
    return int(d.timestamp())


def _sha(x):return hashlib.sha256(x).hexdigest()


def _canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


def source_ref(corpus,conversation,message_id):
    if not all(_label(x) for x in (corpus,conversation,message_id)):
        raise ValueError('invalid source identity')
    return 'chat-msg-'+_sha(_canon((corpus,conversation,message_id)))


def _ref(ref):return type(ref) is str and ref.startswith('chat-msg-') and len(ref)==73 and all(c in '0123456789abcdef' for c in ref[9:])


@dataclass(frozen=True)
class Grant:
    """Trusted host supplies authenticated consent; archive rows cannot grant rights.

    The entire byte bundle (not a path) must be owner-selected. `selected_refs`
    limits admitted message IDs; raw disclosure and human review independently
    opt in per source. Scope/fields/sensitivity and time range are explicit.
    """
    consent_id: str
    corpus: str
    archive_sha256: str
    owner_id: str
    scope: str
    selected_refs: frozenset[str]
    start: str
    end: str  # inclusive sent_at range
    reviewed_refs: frozenset[str]=frozenset()
    raw_refs: frozenset[str]=frozenset()
    allowed_fields: frozenset[str]=frozenset()
    sensitive_fields: frozenset[str]=frozenset()
    revoked_refs: frozenset[str]=frozenset()
    revoked: bool=False


@dataclass(frozen=True)
class MessageMeta:
    ref: str
    corpus: str
    conversation: str
    message_id: str
    role: str
    speaker_ref: str
    sent_at: str
    available_at: str
    scope: str


@dataclass(frozen=True)
class Admitted:
    grant: Grant
    metadata: tuple[MessageMeta,...]
    # Only per-source explicitly opted-in raw text survives the function.
    # Separate tuples are a host API convention, not a malicious-code boundary.
    review_text: tuple[tuple[str,str],...]
    public_text: tuple[tuple[str,str],...]

    def view(self,as_of):
        cutoff=_utc(as_of)
        rows=tuple(m for m in self.metadata if _utc(m.available_at)<=cutoff)
        refs={m.ref for m in rows}
        return rows,tuple((r,t) for r,t in self.public_text if r in refs)

    def host_review(self,as_of):
        """Authorized host-review input only, not a cognition/model API."""
        cutoff=_utc(as_of); refs={m.ref for m in self.metadata if _utc(m.available_at)<=cutoff}
        return tuple((r,t) for r,t in self.review_text if r in refs)


def _validate_grant(g):
    if type(g) is not Grant or not all(_label(x) for x in (g.consent_id,g.corpus,g.owner_id,g.scope)):
        raise ValueError('trusted consent required')
    if type(g.archive_sha256) is not str or len(g.archive_sha256)!=64 or any(c not in '0123456789abcdef' for c in g.archive_sha256):
        raise ValueError('archive digest required')
    if _utc(g.start)>_utc(g.end):raise ValueError('invalid consent time range')
    if type(g.revoked) is not bool:raise ValueError('invalid revocation')
    for s in (g.selected_refs,g.reviewed_refs,g.raw_refs,g.revoked_refs):
        if type(s) is not frozenset or not all(_ref(r) for r in s):raise ValueError('explicit reference sets required')
    if not (g.reviewed_refs | g.raw_refs | g.revoked_refs)<=g.selected_refs:
        raise ValueError('scope expansion forbidden')
    for s in (g.allowed_fields,g.sensitive_fields):
        if type(s) is not frozenset or not all(_label(k) for k in s):raise ValueError('explicit field allowlist required')
    if not g.sensitive_fields<=g.allowed_fields:raise ValueError('sensitive fields not admitted')


def _strict_object(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError('duplicate JSON member')
        result[k]=v
    return result


def admit(data: bytes,grant: Grant)->Admitted:
    """Validate exact local owner-selected bundle; no network/path side effects.

    Any selected source mutation, duplicate divergent message ID, invalid selected
    speaker attribution or out-of-range record fails closed. Non-selected records
    are omitted, not exposed as metadata or text. The host parsed owner-selected
    bytes but does not persist unselected content in the output.
    """
    _validate_grant(grant)
    if grant.revoked:return Admitted(grant,(),(),())
    if type(data) is not bytes or len(data)>MAX_BYTES or _sha(data)!=grant.archive_sha256:
        raise ValueError('unapproved archive bytes')
    admitted={}; reviews={}; public={}; seen={}; present=set()
    for i,line in enumerate(data.splitlines()):
        if i>=MAX_MESSAGES:raise ValueError('row bound exceeded')
        if not line.strip():continue
        try:r=json.loads(line,object_pairs_hook=_strict_object)
        except (UnicodeDecodeError,ValueError) as exc:raise ValueError('invalid canonical JSONL') from exc
        if type(r) is not dict or set(r)!=_FIELDS:
            raise ValueError('invalid canonical message fields')
        ref=source_ref(r['corpus'],r['conversation'],r['message_id'])
        if r['corpus']!=grant.corpus:raise ValueError('foreign corpus in selected archive')
        digest=_sha(_canon(r))
        if ref in seen:
            if seen[ref]!=digest:raise ValueError('conflicting message identity')
            continue
        seen[ref]=digest
        if ref not in grant.selected_refs:continue
        present.add(ref)
        if ref in grant.revoked_refs:continue
        if not all(_label(r[k]) for k in ('speaker_id','scope','role')) or r['role'] not in ROLES or r['scope']!=grant.scope:
            raise ValueError('unadmitted role/scope')
        if (r['speaker_id']==grant.owner_id)!=(r['role']=='owner'):
            raise ValueError('owner attribution inconsistent with grant')
        sent,available=_utc(r['sent_at']),_utc(r['available_at'])
        if not _utc(grant.start)<=sent<=_utc(grant.end) or available<sent:
            raise ValueError('outside approved time / invalid availability')
        if type(r['text']) is not str or len(r['text'])>MAX_TEXT:
            raise ValueError('invalid text')
        speaker_ref='chat-speaker-'+_sha(_canon((r['corpus'],r['speaker_id'])))
        m=MessageMeta(ref,r['corpus'],r['conversation'],r['message_id'],r['role'],speaker_ref,r['sent_at'],r['available_at'],r['scope'])
        admitted[ref]=m
        if ref in grant.reviewed_refs:reviews[ref]=r['text']
        if ref in grant.raw_refs:public[ref]=r['text']
    if present!=grant.selected_refs:raise ValueError('selected source missing from bundle')
    order=tuple(sorted(admitted,key=lambda r:(_utc(admitted[r].available_at),r)))
    return Admitted(grant,tuple(admitted[r] for r in order),
                    tuple((r,reviews[r]) for r in order if r in reviews),
                    tuple((r,public[r]) for r in order if r in public))


@dataclass(frozen=True)
class ReviewedExtract:
    """Host-reviewed proposition tied to message; never run instructions in text.

    Direct owner report classification requires a trusted review of meaning;
    quoted/assistant/third-party/inferred text is attributed only. No default
    lifetime: every proposition carries explicit validity end. `reviewed_at`
    records when this extract became available to cognition. For historical
    synthetic replay it may be the message's then-available time; in real boot-
    strap use actual review/admission time and separately preserve sent_at.
    """
    extract_id: str
    source_ref: str
    review_ref: str
    reviewed_at: str
    key: str
    value: str | None
    claim_kind: str  # owner_report / quoted / assistant_report / third_party_report / inference
    valid_until: str
    sensitive: bool=False
    operation: str='observe'  # observe or revise, revision targets earlier extract ID
    target_extract_id: str|None=None
    confidence: float=1.0


_CLAIMS={'owner_report':'user','quoted':'attributed','assistant_report':'assistant','third_party_report':'third_party','inference':'inferred'}


def extract_ref(source,extract_id):
    return 'chat-fact-'+_sha(_canon((source,extract_id)))


def projection(admitted:Admitted, extracts,*,as_of):
    """Rebuild disposable C01 projection; source revocation removes descendants.

    Caller inputs must be authenticated reviewed extracts; no regex extraction,
    no provider, no automatic conversion of assistant utterances or historical
    suggestions into owner facts. Review ID is a receipt reference, not proof.
    Return snapshot and provenance map; no raw text returned by this path.
    """
    if type(admitted) is not Admitted:raise ValueError('admitted corpus required')
    _validate_grant(admitted.grant); cutoff=_utc(as_of);g=admitted.grant
    metadata={m.ref:m for m in admitted.metadata if _utc(m.available_at)<=cutoff}
    byid={}; roots={}; events=[]; gone=set(); past=[]
    for x in extracts:
        if type(x) is not ReviewedExtract or not _label(x.extract_id) or not _label(x.review_ref) or not _ref(x.source_ref):
            raise ValueError('invalid reviewed receipt')
        at=_utc(x.reviewed_at)
        if at>cutoff:continue
        if x.extract_id in byid and byid[x.extract_id]!=x:raise ValueError('conflicting extract identity')
        if x.extract_id in byid:continue
        byid[x.extract_id]=x;past.append(x)
    # Sorting by availability is deterministic. A revision cannot use another
    # receipt that was not yet present when it was authored.
    past.sort(key=lambda x:(_utc(x.reviewed_at),x.extract_id))
    for x in past:
        m=metadata.get(x.source_ref)
        if m is None or x.source_ref not in g.reviewed_refs or x.source_ref in g.revoked_refs or g.revoked:
            gone.add(x.extract_id);continue
        if not _label(x.key) or x.key not in g.allowed_fields or type(x.sensitive) is not bool or (x.sensitive and x.key not in g.sensitive_fields):
            raise ValueError('reviewed field not authorized')
        # A field designated sensitive cannot be relabelled non-sensitive by extract metadata.
        if x.key in g.sensitive_fields and not x.sensitive:raise ValueError('sensitivity inconsistent')
        if x.value is not None and (type(x.value) is not str or len(x.value)>256):raise ValueError('minimized proposition required')
        if x.claim_kind not in _CLAIMS or x.operation not in ('observe','revise'):
            raise ValueError('unsupported extraction classification/operation')
        if x.claim_kind=='owner_report' and m.role!='owner':raise ValueError('non-owner report as owner fact')
        if x.claim_kind=='assistant_report' and m.role!='assistant':raise ValueError('assistant attribution mismatch')
        if x.claim_kind=='third_party_report' and m.role!='third_party':raise ValueError('third-party attribution mismatch')
        at,until=_utc(x.reviewed_at),_utc(x.valid_until)
        if at<_utc(m.available_at) or until<=at:raise ValueError('invalid effective validity')
        ref=extract_ref(x.source_ref,x.extract_id);target=None
        if x.operation=='revise':
            if x.target_extract_id in gone:
                gone.add(x.extract_id);continue
            old=roots.get(x.target_extract_id)
            if not old:raise ValueError('revision requires earlier admitted extract')
            target=old[0]
            if x.claim_kind!='owner_report' or old[1].claim_kind!='owner_report' or x.key!=old[1].key:
                raise ValueError('revision not attributable to owner of same proposition')
        elif x.target_extract_id is not None:raise ValueError('observe cannot target')
        events.append(Observation(ref,g.owner_id,g.scope,at,x.key,x.value,kind=x.operation,target_ref=target,
                                  valid_until=until,source=_CLAIMS[x.claim_kind],confidence=x.confidence))
        roots[x.extract_id]=(ref,x)
    snap=project(events,subject=g.owner_id,scope=g.scope,now=cutoff)
    # Mapping is evidence lineage only, not raw text or a second authority.
    provenance={ref:{'message_ref':x.source_ref,'review_ref':x.review_ref} for ref,x in roots.values()}
    return snap,provenance
