"""C04 terminal -> C02 utility / C04 action-choice learning proof projection.

The existing admitted action journal is authoritative for execution state only.
Explicit separate benefit receipts supply learning labels, never tool status,
candidate text, or world-obstacle outcomes. No I/O, writes, or permissions.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from ..care_c021.utility import Feedback
from .action_choice import ActionFeedback, normalize_context
from .intervention import ActionEvent, _journal_state


@dataclass(frozen=True)
class BeforeActionContext:
    ref: str
    action_id: str
    scope: str
    goal: str
    operation: str
    signature: str
    captured_at: int
    context: tuple[tuple[str,str], ...]
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class BenefitReceipt:
    ref: str
    action_id: str
    scope: str
    goal: str
    operation: str
    signature: str
    observed_at: int
    source: str  # user or independent_outcome; host-verified/admitted
    outcome: str  # beneficial, not_beneficial, unknown, declined
    evidence_refs: tuple[str, ...]
    verified: bool = False
    valid_until: int | None = None


@dataclass(frozen=True)
class FeedbackProjection:
    action_feedback: tuple[ActionFeedback, ...]
    utility_feedback: tuple[Feedback, ...]
    dependencies: tuple[tuple[str, tuple[str, ...]], ...]
    declined_goals: frozenset[str]
    rejected: tuple[tuple[str,str], ...]


def _label(x):
    return type(x) is str and 0<len(x)<=160 and bool(x.strip())


def _tick(x):
    return type(x) is int and x>=0


def _digest_label(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def _refs(x):
    return (type(x) is tuple and 0<len(x)<=128 and all(_label(r) for r in x)
            and len(set(x))==len(x))


def action_record_ref(event: ActionEvent) -> str:
    """Content-bound fixture receipt selector; upstream host grants authority.

    Hashing does not authenticate a caller-provided event. The native admitted
    event/source authority must precede this projection; no new signature or
    fact store is asserted here.
    """
    if type(event) is not ActionEvent:
        raise ValueError("action record type")
    raw=json.dumps(asdict(event),sort_keys=True,ensure_ascii=False,
                   separators=(",",":"),allow_nan=False).encode()
    return "care-action-receipt-"+sha256(raw).hexdigest()


def _bind(row, accepted):
    return (row.action_id,row.scope,row.goal,row.operation,row.signature)==(
        accepted.action_id,accepted.scope,accepted.goal,accepted.operation,accepted.signature)


def _empty(reason):
    return FeedbackProjection((),(),(),frozenset(),(("*",reason),))


def project_feedback(journal, contexts, benefit_receipts, *, scope, now,
                     allowed_refs, max_age=30) -> FeedbackProjection:
    """Project currently authorized past evidence, one observed vote per action.

    A fresh projection is required before each downstream selection; stale
    projected rows cannot be detached from their dependencies or become a
    second memory store. Explicit refusal is independent of expiring benefit.
    Retain admitted owner permission/refusal controls outside this projection.
    """
    if (not _label(scope) or not _tick(now) or not _tick(max_age)
            or type(allowed_refs) not in (set,frozenset)
            or not all(_label(r) for r in allowed_refs)):
        return _empty("invalid_projection_authority")
    allowed=frozenset(allowed_refs)
    try:
        rows=[]
        last=-1
        for index,event in enumerate(journal):
            if index>=8192:
                return _empty("action_journal_capacity")
            if type(event) is not ActionEvent:
                return _empty("invalid_action_journal")
            if event.scope!=scope:
                continue
            if (not _tick(event.at) or event.at<last or not _label(event.action_id)
                    or not _label(event.goal) or not _refs(event.refs)
                    or not _digest_label(event.signature) or not _digest_label(event.effect_key)
                    or type(event.reason) is not str or type(event.operation) is not str):
                return _empty("invalid_action_journal")
            last=event.at
            # Caller must supply as-of past prefix; do not consume future labels.
            # An accepted action still outstanding at now remains unlearned.
            if event.at>=now:
                continue
            rows.append(event)
            if len(rows)>8192:
                return _empty("action_journal_capacity")
        recorded,*_=_journal_state(rows)
    except (ValueError,TypeError,AttributeError,OverflowError):
        return _empty("invalid_action_journal")

    # Scope-specific admitted contexts and explicit benefit rows. Duplicate
    # equivalent references do not add observations; conflicting source refs
    # fail closed for the relevant action(s), never silently last-write-win.
    rejected=[]
    invalid=set()
    context_rows={}
    benefit_rows={}
    claimed_refs={}
    bad_refs=set()
    def admit_ref(row, role, normalized, table):
        old=claimed_refs.get(row.ref)
        if old is not None and old!=(role,normalized):
            bad_refs.add(row.ref)
            invalid.add(row.action_id)
            invalid.add(old[1].action_id)
            rejected.append((row.action_id,"conflicting_source_ref"))
            return
        claimed_refs[row.ref]=(role,normalized)
        table.setdefault(row.action_id,{})[row.ref]=normalized
    try:
        for index,row in enumerate(contexts):
            if index>=8192:
                return _empty("context_capacity")
            if type(row) is not BeforeActionContext:
                return _empty("invalid_context_receipt_type")
            if row.scope!=scope or row.ref not in allowed:
                continue
            if not _tick(row.captured_at) or row.captured_at>=now:
                rejected.append((row.action_id,"context_future_or_invalid"))
                invalid.add(row.action_id)
                continue
            if (not _label(row.ref) or not _label(row.action_id) or not _refs(row.evidence_refs)
                    or not set(row.evidence_refs)<=allowed):
                invalid.add(row.action_id);rejected.append((row.action_id,"invalid_context_proof"));continue
            try:
                normalized=BeforeActionContext(row.ref,row.action_id,row.scope,row.goal,row.operation,
                    row.signature,row.captured_at,normalize_context(row.context),tuple(sorted(row.evidence_refs)))
            except ValueError:
                invalid.add(row.action_id);rejected.append((row.action_id,"invalid_context_fields"));continue
            if not normalized.context:
                invalid.add(row.action_id);rejected.append((row.action_id,"empty_context"));continue
            admit_ref(row,"context",normalized,context_rows)
        for index,row in enumerate(benefit_receipts):
            if index>=8192:
                return _empty("benefit_capacity")
            if type(row) is not BenefitReceipt:
                return _empty("invalid_benefit_receipt_type")
            if row.scope!=scope or row.ref not in allowed:
                continue
            if not _tick(row.observed_at) or row.observed_at>=now:
                rejected.append((row.action_id,"benefit_not_prior"));continue
            if (not _label(row.ref) or not _label(row.action_id) or row.source not in {"user","independent_outcome"}
                    or row.outcome not in {"beneficial","not_beneficial","unknown","declined"}
                    or row.verified is not True or not _refs(row.evidence_refs)
                    or not set(row.evidence_refs)<=allowed
                    or row.ref in row.evidence_refs
                    or (row.outcome=="declined" and row.source!="user")
                    or (row.valid_until is not None and (not _tick(row.valid_until)
                                                        or row.valid_until<=row.observed_at))):
                rejected.append((row.action_id,"invalid_or_unverified_benefit"));continue
            normalized=BenefitReceipt(row.ref,row.action_id,row.scope,row.goal,row.operation,row.signature,
                                     row.observed_at,row.source,row.outcome,tuple(sorted(row.evidence_refs)),
                                     row.verified,row.valid_until)
            admit_ref(row,"benefit",normalized,benefit_rows)
        if len(claimed_refs)>8192:
            return _empty("feedback_capacity")
    except (ValueError,TypeError,AttributeError):
        return _empty("invalid_feedback_stream")

    action_feedback=[]
    utility_feedback=[]
    dependencies=[]
    declines=set()
    action_proof_refs={action_record_ref(e) for e in rows}
    admitted_context_refs={r for entry in context_rows.values() for k,r in entry.items()}
    context_support_refs={r for row in admitted_context_refs for r in row.evidence_refs}
    # Receipt identities of different roles must not become each other's proof.
    context_ids={r.ref for r in admitted_context_refs}
    benefit_ids={r for entry in benefit_rows.values() for r in entry}
    def add(ref,accepted,context,outcome,at,basis,valid_until=None):
        decline=outcome=="declined"
        value={"beneficial":True,"not_beneficial":False,"unknown":None,"declined":None}[outcome]
        if decline:
            declines.add(accepted.goal)
        action_feedback.append(ActionFeedback(ref,scope,accepted.goal,context,accepted.operation,
                                              value,at,verified=True,declined=decline,valid_until=valid_until))
        utility_feedback.append(Feedback(ref,scope,accepted.goal,context,value,declined=decline))
        dependencies.append((ref,tuple(dict.fromkeys(basis))))

    for action_id,(accepted,terminal) in recorded.items():
        if terminal is None:
            rejected.append((action_id,"unsettled_action"));continue
        a_ref,t_ref=action_record_ref(accepted),action_record_ref(terminal)
        if not {a_ref,t_ref}<=allowed:
            rejected.append((action_id,"withdrawn_action_proof"));continue

        # Terminal C04 decline is an actual verified explicit refusal in this
        # fixture, not tool failure or lack of response. Do not attach sensitive
        # historical context to a consent veto; it applies across contexts.
        if (terminal.kind=="declined" and accepted.operation=="ask_user"
                and terminal.reason=="synthetic_user_explicit_refusal"):
            add(t_ref,accepted,(),"declined",terminal.at,(a_ref,t_ref))
            continue

        verified=[]
        for row in benefit_rows.get(action_id,{}).values():
            if (row.ref in bad_refs or not _bind(row,accepted) or row.observed_at<=terminal.at
                    or row.ref in action_proof_refs|context_ids|set(accepted.refs)
                    or set(row.evidence_refs)&(action_proof_refs|context_ids|benefit_ids|
                                              context_support_refs|set(accepted.refs))):
                rejected.append((action_id,"benefit_binding_or_independence"));continue
            # Explicit user refusal independent of stale utility or context.
            # Ordinary observations expire; a decline cannot be numerically
            # outweighed or age back into permission.
            if row.outcome=="declined":
                verified.append(row);continue
            if (now-row.observed_at>max_age or
                    (row.valid_until is not None and now>=row.valid_until)):
                rejected.append((action_id,"stale_benefit"));continue
            verified.append(row)
        refusals=[r for r in verified if r.outcome=="declined"]
        if refusals:
            rows_=sorted(refusals,key=lambda r:(r.observed_at,r.ref))
            r=rows_[0]
            add(r.ref,accepted,(),"declined",r.observed_at,(a_ref,t_ref,r.ref,*r.evidence_refs))
            continue
        if action_id in invalid:
            continue
        if terminal.kind not in {"succeeded","failed"}:
            rejected.append((action_id,"action_state_unlearnable"));continue
        if not set(accepted.refs)<=allowed:
            rejected.append((action_id,"withdrawn_before_action_support"));continue
        views=[]
        for row in context_rows.get(action_id,{}).values():
            if (not _bind(row,accepted) or row.captured_at>=accepted.at
                    or not set(row.evidence_refs)<=set(accepted.refs)
                    or row.ref in action_proof_refs|benefit_ids|set(accepted.refs)):
                rejected.append((action_id,"context_binding_or_time"))
                invalid.add(action_id)
                continue
            views.append(row)
        if not views or action_id in invalid:
            rejected.append((action_id,"missing_valid_context"));continue
        if len({(r.captured_at,r.context,r.evidence_refs) for r in views})!=1:
            rejected.append((action_id,"conflicting_before_action_context"));continue
        context=min(views,key=lambda r:r.ref)
        known={r.outcome for r in verified if r.outcome!="unknown"}
        if len(known)>1:
            rejected.append((action_id,"conflicting_benefit_outcomes"));continue
        if not verified:
            # Includes tool succeeded with no independent user/benefit record.
            continue
        outcome=next(iter(known),"unknown")
        # One action -> one experience vote. Choose one actual source, not
        # multiple duplicated positive confirmations.
        r=min((r for r in verified if r.outcome==outcome),key=lambda r:(r.observed_at,r.ref))
        add(r.ref,accepted,context.context,outcome,r.observed_at,
            (a_ref,t_ref,context.ref,*accepted.refs,*context.evidence_refs,r.ref,*r.evidence_refs),
            r.valid_until)
    return FeedbackProjection(tuple(action_feedback),tuple(utility_feedback),tuple(dependencies),
                              frozenset(declines),tuple(rejected))
