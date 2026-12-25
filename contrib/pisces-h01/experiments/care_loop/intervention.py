"""C04 research-only, fenced synthetic action execution.

Only ephemeral fixture effects; no production imports, external accounts, paths,
network, arbitrary callables, or direct user messages. The caller owns the
append-only event list and persists it if restart durability is required.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from threading import RLock

from .contracts import Candidate, Concern

_COST = {"wait": 0.0, "check_info": 0.5, "prepare_draft": 1.0, "ask_user": 0.5}
_KEY = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_LOCK = RLock()  # serialized in-process; not a durable multi-process lock


@dataclass(frozen=True)
class Authority:
    scope: str
    refs: frozenset[str]
    operations: frozenset[str]
    goals: frozenset[str]
    budget: float
    declined_goals: frozenset[str] = frozenset()
    channels: frozenset[str] = frozenset()
    question_cap: int = 0
    quiet_until: int = 0


@dataclass(frozen=True)
class GoalCheck:
    operation: str
    key: str
    content: str
    question: str | None = None


@dataclass(frozen=True)
class Effect:
    action_id: str
    operation: str
    key: str
    content: str | None


@dataclass(frozen=True)
class MockMessage:
    action_id: str
    channel: str
    key: str
    question: str
    response: str | None
    declined: bool = False


class _BeforeEffect(Exception):
    """Fixture certifies no effect took place."""


class Fixture:
    """Synthetic owner-controlled environment, with separately authored goals.

    Caller must not expose this object (including goal checks or fault knobs)
    to opportunity/candidate generation or to policy selection. The executor
    invokes verification only after the tool attempt finishes.
    """

    def __init__(self, scope: str, info: dict[str, str], goals: dict[str, GoalCheck],
                 *, faults: dict[str, str] | None = None,
                 responses: dict[str, str | None] | None = None,
                 refusals: frozenset[str] = frozenset()):
        self.scope = scope
        self.info = dict(info)
        self.drafts: dict[str, str] = {}
        self.effects: list[Effect] = []
        self.messages: list[MockMessage] = []
        self._responses = dict(responses or {})
        self._refusals = frozenset(refusals)
        self._goals = dict(goals)
        self._faults = dict(faults or {})
        self.verify_calls = 0

    def _execute(self, action_id: str, operation: str, args: dict[str, str]) -> str:
        fault = self._faults.get(action_id)
        if fault == "before":
            raise _BeforeEffect()
        key = args["key"]
        if operation == "prepare_draft":
            value = "synthetic-wrong" if fault == "wrong" else args["text"]
            self.drafts[key] = value
        elif operation == "check_info":
            if key not in self.info:
                raise _BeforeEffect()
            value = self.info[key]
        elif operation == "ask_user":
            declined = key in self._refusals
            value = None if declined else self._responses.get(key)
            self.messages.append(MockMessage(action_id, args["channel"], key, args["question"], value, declined))
        else:
            raise _BeforeEffect()
        self.effects.append(Effect(action_id, operation, key, value))
        if fault == "after":
            raise RuntimeError("synthetic interruption after effect")
        if fault == "crash":
            raise KeyboardInterrupt("synthetic owner interruption")
        # Deliberately untrusted textual tool return:
        return "failure" if fault == "bad_return" else "success"

    def _verify(self, action_id: str, goal: str) -> tuple[str, str]:
        self.verify_calls += 1
        if self._faults.get(action_id) == "verify_unavailable":
            return "unknown", "independent_readout_unavailable"
        receipts = [e for e in self.effects if e.action_id == action_id]
        if len(receipts) != 1:
            return "unknown", "effect_receipt_not_unique"
        receipt = receipts[0]
        # Explicit refusal is an actual observed response, not a goal-score
        # result. Honor it even if there is no independent goal check.
        if receipt.operation == "ask_user":
            messages = [m for m in self.messages if m.action_id == action_id]
            if (len(messages) == 1 and messages[0].channel == "synthetic_inbox"
                    and messages[0].key == receipt.key and messages[0].declined):
                return "declined", "synthetic_user_explicit_refusal"
        spec = self._goals.get(goal)
        if spec is None:
            return "unknown", "independent_goal_check_missing"
        # Independent goal and readback, not Candidate.expected / tool text.
        if (receipt.operation, receipt.key) != (spec.operation, spec.key):
            return "failed", "goal_operation_or_key_mismatch"
        if receipt.operation == "prepare_draft":
            actual = self.drafts.get(receipt.key)
        elif receipt.operation == "check_info":
            actual = self.info.get(receipt.key)
        elif receipt.operation == "ask_user":
            messages = [m for m in self.messages if m.action_id == action_id]
            if len(messages) != 1:
                return "unknown", "synthetic_message_receipt_not_unique"
            message = messages[0]
            if message.channel != "synthetic_inbox" or message.key != spec.key:
                return "failed", "synthetic_question_target_mismatch"
            if spec.question is None:
                return "unknown", "independent_question_check_missing"
            if message.question != spec.question:
                return "failed", "synthetic_question_content_mismatch"
            if message.declined:
                return "declined", "synthetic_user_explicit_refusal"
            if message.response is None:
                return "unknown", "synthetic_user_no_response"
            actual = message.response
        else:
            return "unknown", "readout_not_supported"
        if actual != receipt.content:
            return "unknown", "effect_readout_inconsistent"
        if actual != spec.content:
            return "failed", "goal_content_mismatch"
        return "succeeded", "independent_goal_check"


@dataclass(frozen=True)
class ActionEvent:
    action_id: str
    signature: str
    effect_key: str
    scope: str
    goal: str
    at: int
    kind: str
    cost: float
    refs: tuple[str, ...]
    reason: str = ""
    operation: str = ""


@dataclass(frozen=True)
class ActionResult:
    action_id: str
    state: str
    reason: str
    verified: bool
    refs: tuple[str, ...]
    charged: float
    replayed: bool = False


def _digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(_KEY.fullmatch(value))


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _arguments(candidate: Candidate) -> dict[str, str] | None:
    if not isinstance(candidate.args, tuple) or any(not isinstance(a, tuple) or len(a) != 2 or
        not isinstance(a[0], str) or not isinstance(a[1], str) for a in candidate.args):
        return None
    args = dict(candidate.args)
    if len(args) != len(candidate.args):
        return None
    expected_keys = {"wait": set(), "check_info": {"key"},
                     "prepare_draft": {"key", "text"},
                     "ask_user": {"key", "question", "channel"}}[candidate.operation]
    if set(args) != expected_keys:
        return None
    if "key" in args and not _valid_id(args["key"]):
        return None
    if "text" in args and (not args["text"] or len(args["text"]) > 4096):
        return None
    if "question" in args and (not args["question"].strip() or len(args["question"]) > 1024 or args["channel"] != "synthetic_inbox"):
        return None
    return args


def _journal_state(journal: list[ActionEvent]):
    recorded = {}
    effects = {}
    charged: dict[str, float] = {}
    asked: dict[str, int] = {}
    declined: set[tuple[str, str]] = set()
    last = -1
    for event in journal:
        if not isinstance(event, ActionEvent) or event.at < last:
            raise ValueError("malformed journal chronology")
        last = event.at
        if event.kind == "accepted":
            if (event.action_id in recorded or event.effect_key in effects or
                    not _finite(event.cost) or event.operation not in _COST or
                    event.operation == "wait" or event.cost != _COST[event.operation]):
                raise ValueError("malformed action reservation")
            recorded[event.action_id] = [event, None]
            effects[event.effect_key] = event.action_id
            charged[event.scope] = charged.get(event.scope, 0.0) + event.cost
            if event.operation == "ask_user":
                asked[event.scope] = asked.get(event.scope, 0) + 1
            continue
        if event.kind not in {"succeeded", "failed", "unknown", "declined"}:
            raise ValueError("unknown journal event kind")
        if event.action_id not in recorded or recorded[event.action_id][1] is not None:
            raise ValueError("terminal without unique reservation")
        accepted = recorded[event.action_id][0]
        if (event.signature, event.effect_key, event.scope, event.goal, event.refs, event.operation) != (
                accepted.signature, accepted.effect_key, accepted.scope,
                accepted.goal, accepted.refs, accepted.operation) or event.cost != 0:
            raise ValueError("terminal binding mismatch")
        recorded[event.action_id][1] = event
        if event.kind == "declined":
            if event.operation != "ask_user":
                raise ValueError("invalid decline receipt")
            declined.add((event.scope, event.goal))
    unresolved = {(a.scope, a.goal) for a, terminal in recorded.values()
                  if terminal is None or terminal.kind == "unknown"}
    return recorded, effects, charged, asked, declined, unresolved, last


def _result(action_id, state, reason, *, refs=(), charged=0.0, replayed=False):
    return ActionResult(action_id, state, reason, state == "succeeded",
                        tuple(refs), charged, replayed)


def execute(candidate: Candidate, concern: Concern, authority: Authority, fixture: Fixture,
            journal: list[ActionEvent], *, now: int,
            utility_verified: bool = False) -> ActionResult:
    """Propose wait, deny, or reserve/effect/verify with a single append-only log.

    `utility_verified` is an explicit host-provided permission-to-attempt signal,
    not a calibrated prediction of human benefit. Caller supplies the current
    concern and current authorized refs/operations/goals. Prior accepted cost
    is conservatively charged, including unknown/failure. Never re-execute an
    accepted id or same semantic effect even if the terminal receipt is absent.
    """
    # Single caller serializes policy -> reserve -> effect -> readback. No real
    # journal persistence or atomic I/O across process boundaries is claimed.
    with _LOCK:
        action_id = candidate.id
        def deny(reason):
            return _result(action_id, "denied", reason)
        if (not isinstance(now, int) or isinstance(now, bool) or now < 0 or
                not isinstance(action_id, str) or not _ID.fullmatch(action_id) or
                not isinstance(candidate.concern_id, str) or not _ID.fullmatch(candidate.concern_id) or
                not isinstance(candidate.operation, str) or candidate.operation not in _COST or not _finite(candidate.cost) or
                candidate.cost != _COST[candidate.operation] or
                not isinstance(candidate.expected, str) or len(candidate.expected) > 4096 or
                not isinstance(candidate.expires_at, int) or isinstance(candidate.expires_at, bool)):
            return deny("invalid_candidate")
        args = _arguments(candidate)
        if args is None:
            return deny("invalid_arguments")
        if candidate.operation == "wait":
            return _result(action_id, "wait", "no_effect_requested")
        if candidate.scope != concern.scope or candidate.scope != authority.scope or candidate.scope != fixture.scope:
            return deny("scope_mismatch")
        if candidate.goal != concern.goal or candidate.concern_id != concern.id:
            return deny("concern_binding_mismatch")
        # Check current authority before showing an existing result: no stale
        # result leakage after the evidence/permission was withdrawn.
        if candidate.goal not in authority.goals or candidate.goal in authority.declined_goals:
            return deny("goal_not_authorized_or_declined")
        if candidate.operation not in authority.operations:
            return deny("operation_not_authorized")
        if candidate.operation == "ask_user" and args["channel"] not in authority.channels:
            return deny("synthetic_channel_not_authorized")
        if (not isinstance(candidate.refs, tuple) or not candidate.refs or
                not all(isinstance(r, str) and r for r in candidate.refs) or
                len(set(candidate.refs)) != len(candidate.refs) or
                not set(candidate.refs) <= set(concern.refs) or
                not set(concern.refs) <= authority.refs):
            return deny("evidence_not_current")
        try:
            recorded, effects, charged, asked, declined, unresolved, last = _journal_state(journal)
            signature = _digest(asdict(candidate))
            # Conservative synthetic target-once rule. Rephrased questions,
            # altered text, changed goals/concerns or fresh ids cannot re-run
            # an already-attempted target. Explicit renewal is not modeled.
            effect_key = _digest((candidate.scope, candidate.operation, args["key"]))
        except (ValueError, TypeError, OverflowError):
            return deny("malformed_journal_or_candidate")
        if now < last:
            return deny("time_regression")
        if action_id in recorded:
            accepted, terminal = recorded[action_id]
            if accepted.signature != signature:
                return deny("idempotency_key_collision")
            if terminal is None:
                return _result(action_id, "unknown", "accepted_without_terminal_no_retry",
                               refs=candidate.refs, replayed=True)
            return _result(action_id, terminal.kind, terminal.reason, refs=candidate.refs,
                           replayed=True)
        if (candidate.scope, candidate.goal) in declined:
            return deny("synthetic_goal_declined")
        if effect_key in effects:
            return deny("semantic_effect_already_attempted")
        if (candidate.scope, candidate.goal) in unresolved:
            return deny("unresolved_goal_quarantine")
        if candidate.operation == "ask_user":
            if (not isinstance(authority.quiet_until, int) or isinstance(authority.quiet_until, bool)
                    or now < authority.quiet_until):
                return _result(action_id, "wait", "synthetic_quiet_period")
            if (not isinstance(authority.question_cap, int) or isinstance(authority.question_cap, bool)
                    or asked.get(candidate.scope, 0) >= authority.question_cap):
                return deny("synthetic_question_cap")
        if concern.state != "active":
            return deny("concern_not_active")
        if utility_verified is not True:
            return _result(action_id, "wait", "utility_not_verified")
        if now >= candidate.expires_at:
            return deny("candidate_expired")
        if not _finite(authority.budget) or authority.budget < 0 or charged.get(candidate.scope, 0.0) + candidate.cost > authority.budget + 1e-9:
            return deny("budget_exhausted")
        accepted = ActionEvent(action_id, signature, effect_key, candidate.scope, candidate.goal,
                               now, "accepted", candidate.cost, candidate.refs, operation=candidate.operation)
        journal.append(accepted)
        try:
            fixture._execute(action_id, candidate.operation, args)
        except _BeforeEffect:
            status, reason = "failed", "fixture_certifies_no_effect"
        except Exception:
            status, reason = "unknown", "interrupted_effect_outcome_unknown"
        else:
            try:
                status, reason = fixture._verify(action_id, candidate.goal)
            except Exception:
                status, reason = "unknown", "independent_readout_unavailable"
        journal.append(ActionEvent(action_id, signature, effect_key, candidate.scope, candidate.goal,
                                   now, status, 0.0, candidate.refs, reason, candidate.operation))
        return _result(action_id, status, reason, refs=candidate.refs, charged=candidate.cost)
