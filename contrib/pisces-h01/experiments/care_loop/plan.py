"""C04.3 offline finite-state plan from observed synthetic tool effects.

No fixture/evaluator access in plan_next; no prewritten solution, new scheduler
or production action capability. Execution below is strictly an in-memory
synthetic owner fixture plus caller-owned append-only action receipts.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import defaultdict
from hashlib import sha256
from heapq import heappush, heappop
import json
import math
from threading import RLock

State=tuple[tuple[str,str],...]
MIN_OBSERVATIONS=2
MAX_RECEIPTS=4096
MAX_STATES=512
MAX_TOOLS=64
MAX_REFS=128
_LOCK=RLock()


@dataclass(frozen=True)
class TransitionReceipt:
    ref: str
    scope: str
    before: State
    operation: str
    after: State|None
    at: int
    verified: bool=False
    valid_until: int|None=None


@dataclass(frozen=True)
class StandingGoal:
    id: str
    scope: str
    desired: State
    refs: tuple[str,...]
    expires_at: int|None=None


@dataclass(frozen=True)
class PlanAuthority:
    scope: str
    refs: frozenset[str]
    operations: frozenset[str]
    goals: frozenset[str]
    budget: float
    declined_goals: frozenset[str]=frozenset()


@dataclass(frozen=True)
class Tool:
    id: str
    cost: float


@dataclass(frozen=True)
class PlanChoice:
    operation: str|None
    status: str
    path: tuple[str,...]
    expected_after: State|None
    cost: float
    next_cost: float
    refs: tuple[str,...]
    reason: str
    at: int


@dataclass(frozen=True)
class Edge:
    before: State
    operation: str
    after: State
    cost: float
    refs: tuple[str,...]


def _label(x):
    return type(x) is str and bool(x.strip()) and len(x)<=160

def _tick(x):
    return type(x) is int and x>=0

def _finite(x):
    return type(x) in (float,int) and math.isfinite(x)

def _state(s):
    if type(s) is not tuple or not (0<len(s)<=16) or any(
      type(kv) is not tuple or len(kv)!=2 or not all(_label(x) for x in kv) for kv in s):
        raise ValueError("invalid typed state")
    if len({kv[0] for kv in s})!=len(s):
        raise ValueError("ambiguous typed state key")
    return tuple(sorted(s))

def _schema(s):
    return tuple(k for k,_ in s)

def _digest(x):
    return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,
                             separators=(",",":"),allow_nan=False).encode()).hexdigest()

def satisfies(state: State, desired: State)->bool:
    facts=dict(_state(state))
    return all(facts.get(k)==v for k,v in _state(desired))


def _admit(current,goal,tools,authority,current_refs,now,utility_verified,remaining_budget):
    if not _tick(now):
        raise ValueError("invalid time")
    if (not _label(goal.id) or goal.scope!=authority.scope or goal.id not in authority.goals
        or goal.id in authority.declined_goals):
        raise ValueError("goal_not_authorized_or_declined")
    if utility_verified is not True:
        raise ValueError("utility_not_verified")
    if goal.expires_at is not None and (not _tick(goal.expires_at) or now>=goal.expires_at):
        raise ValueError("goal_expired")
    if (not current_refs or not goal.refs or not all(_label(r) for r in (*current_refs,*goal.refs))
        or not (set(current_refs)|set(goal.refs))<=authority.refs):
        raise ValueError("current_or_goal_evidence_not_admitted")
    if not _finite(authority.budget) or authority.budget<0:
        raise ValueError("invalid_budget")
    budget=authority.budget if remaining_budget is None else remaining_budget
    if not _finite(budget) or not 0<=budget<=authority.budget:
        raise ValueError("invalid_available_budget")
    normalized=_state(current); desired=_state(goal.desired)
    if not set(_schema(desired))<=set(_schema(normalized)):
        raise ValueError("missing_desired_field")
    manifest={}
    for tool in tools:
        if type(tool) is not Tool or not _label(tool.id) or not _finite(tool.cost) or tool.cost<=0:
            raise ValueError("invalid_tool_manifest")
        if tool.id in manifest and manifest[tool.id]!=tool:
            raise ValueError("ambiguous_tool_cost")
        manifest[tool.id]=tool
    if len(manifest)>MAX_TOOLS:
        raise ValueError("tool_capacity")
    manifest={k:t for k,t in manifest.items() if k in authority.operations}
    return normalized,desired,manifest,float(budget)


def _edges(history,authority,manifest,now,max_age,schema,blocked):
    seen={}
    grouped=defaultdict(lambda: defaultdict(set))
    for row in history:
        if type(row) is not TransitionReceipt:
            raise ValueError("invalid_transition_receipt")
        if row.scope!=authority.scope or row.ref not in authority.refs:
            continue
        if not _tick(row.at):
            raise ValueError("invalid_receipt_tick")
        if row.at>=now:
            continue
        if (not _label(row.ref) or not _label(row.operation) or type(row.verified) is not bool or
           (row.valid_until is not None and (not _tick(row.valid_until) or row.valid_until<=row.at))):
            raise ValueError("invalid_transition_receipt")
        before=_state(row.before); after=_state(row.after) if row.after is not None else None
        record=(row.operation,before,after,row.verified,row.at,row.valid_until)
        if row.ref in seen and seen[row.ref]!=record:
            raise ValueError("conflicting_receipt_id")
        seen[row.ref]=record
        if len(seen)>MAX_RECEIPTS:
            raise ValueError("receipt_capacity")
        if (row.operation not in manifest or not row.verified or after is None
            or now-row.at>max_age or (row.valid_until is not None and now>=row.valid_until)
            or _schema(before)!=schema or (before,row.operation) in blocked):
            continue
        grouped[before,row.operation][after].add(row.ref)
    graph=defaultdict(list)
    states=set()
    for (before,op),outcomes in sorted(grouped.items()):
        if len(outcomes)!=1:
            continue
        after,support=next(iter(outcomes.items()))
        if len(support)<MIN_OBSERVATIONS or _schema(after)!=schema:
            continue
        states.update((before,after))
        if len(states)>MAX_STATES:
            raise ValueError("state_capacity")
        # Minimum two evidence refs suffice for deterministic support here,
        # while all admitted outcomes were checked for contradictions.
        refs=tuple(sorted(support)[:MIN_OBSERVATIONS])
        graph[before].append(Edge(before,op,after,manifest[op].cost,refs))
    return graph


def plan_next(current: State, goal: StandingGoal, tools, receipts, authority: PlanAuthority,
              *, current_refs,now:int,utility_verified:bool=False,
              remaining_budget:float|None=None,mode:str="plan",max_age:int=30,
              blocked_edges=frozenset())->PlanChoice:
    """Pure bounded Dijkstra; no fixture input, no effect.

    All policies use the same learned deterministic graph and authority.
    The proposed path is audit only; first edge may be executed separately.
    """
    current_refs=tuple(current_refs)
    base=tuple(sorted(set(current_refs)|set(goal.refs)))
    def wait(reason,status="wait"):
        return PlanChoice(None,status,(),None,0.,0.,base[:MAX_REFS],reason,now)
    try:
        if mode not in ("plan","greedy","one_step") or not _tick(max_age):
            return wait("invalid_policy")
        if len(base)>MAX_REFS:
            return wait("base_provenance_capacity")
        state,desired,manifest,budget=_admit(current,goal,tools,authority,current_refs,now,
                                             utility_verified,remaining_budget)
        if satisfies(state,desired):
            return wait("standing_goal_satisfied","satisfied")
        blocked=frozenset((_state(s),o) for s,o in blocked_edges)
        graph=_edges(receipts,authority,manifest,now,max_age,_schema(state),blocked)
    except (ValueError,TypeError,OverflowError) as exc:
        return wait(str(exc))
    if not graph.get(state):
        return wait("no_supported_current_transition")
    path=None
    if mode in ("greedy","one_step"):
        candidates=[e for e in graph[state] if e.cost<=budget+1e-9
                    and (mode!="one_step" or satisfies(e.after,desired))]
        if candidates:
            path=(min(candidates,key=lambda e:(e.cost,e.operation,e.after)),)
    else:
        # Positive edge costs; deterministic tie ordering by public op IDs.
        # One best tuple per reachable state, bounded by graph capacity.
        frontier=[(0.,(),state,())]
        best={state:(0.,())}
        while frontier:
            cost,ids,node,steps=heappop(frontier)
            if best.get(node)!=(cost,ids):
                continue
            if satisfies(node,desired):
                path=steps; break
            for edge in graph.get(node,()):
                newcost=cost+edge.cost
                if newcost>budget+1e-9:
                    continue
                newids=ids+(edge.operation,)
                key=(newcost,newids)
                if key<best.get(edge.after,(math.inf,())):
                    best[edge.after]=key
                    heappush(frontier,(newcost,newids,edge.after,steps+(edge,)))
    if not path:
        return wait("no_supported_path_within_budget")
    cited=tuple(sorted(set(base)|{r for edge in path for r in edge.refs}))
    if len(cited)>MAX_REFS:
        return wait("path_provenance_capacity")
    first=path[0]
    return PlanChoice(first.operation,"select",tuple(e.operation for e in path),
                      first.after,sum(e.cost for e in path),first.cost,cited,
                      "shortest_supported_path" if mode=="plan" else mode,now)


@dataclass(frozen=True)
class SyntheticEffect:
    step_id: str
    operation: str
    before: State
    after: State


class _NoEffect(Exception):
    pass


class PlanFixture:
    """Owner-side opaque synthetic tool transition table and actual effects.

    Never pass to plan_next. Goal state is standing visible input, not a
    hidden target table lookup. Hidden transitions are executed by the fixture
    only after independent action fence succeeds.
    """
    def __init__(self,scope:str,initial:State,transitions:dict[tuple[State,str],State],
                 *,faults:dict[str,str]|None=None):
        self.scope=scope
        self._state=_state(initial)
        self._transitions={(_state(s),op):_state(v) for (s,op),v in transitions.items()}
        self._faults=dict(faults or {})
        self.effects:list[SyntheticEffect]=[]
    def read_visible(self):
        return self._state
    def _apply(self,step_id,operation):
        fault=self._faults.get(step_id)
        before=self._state
        if fault=="before" or (before,operation) not in self._transitions:
            raise _NoEffect()
        self._state=self._transitions[before,operation]
        self.effects.append(SyntheticEffect(step_id,operation,before,self._state))
        if fault=="after":
            raise RuntimeError("synthetic post-effect interruption")
        if fault=="crash":
            raise KeyboardInterrupt("synthetic crash")
        return "failure" if fault=="bad_return" else "success"
    def _readback(self,step_id):
        if self._faults.get(step_id)=="readback_unavailable":
            raise RuntimeError("synthetic readback unavailable")
        effects=[e for e in self.effects if e.step_id==step_id]
        if len(effects)!=1 or effects[0].after!=self.read_visible():
            raise RuntimeError("unbound fixture readback")
        return self.read_visible()


@dataclass(frozen=True)
class StepEvent:
    step_id: str
    signature: str
    scope: str
    goal_id: str
    operation: str
    before: State
    expected_after: State
    actual_after: State|None
    cost: float
    refs: tuple[str,...]
    at: int
    kind: str
    reason: str=""


@dataclass(frozen=True)
class StepResult:
    state: str
    reason: str
    actual_after: State|None
    receipt: TransitionReceipt|None
    charged: float
    replayed: bool=False


def _journal(events,scope,goal):
    records={}
    blocked=set()
    spent=0.
    last=-1
    for event in events:
        if type(event) is not StepEvent or not _tick(event.at) or event.at<last:
            raise ValueError("malformed_step_journal")
        last=event.at
        if event.kind=="accepted":
            if event.step_id in records or not _finite(event.cost) or event.cost<=0 or event.actual_after is not None:
                raise ValueError("invalid_step_reservation")
            records[event.step_id]=[event,None]
            if event.scope==scope:
                spent+=event.cost
                if event.goal_id==goal:
                    key=(event.before,event.operation)
                    if key in blocked:
                        raise ValueError("duplicate_step_effect")
                    blocked.add(key)
        else:
            if event.kind not in ("succeeded","mismatch","failed","unknown") or event.step_id not in records:
                raise ValueError("invalid_step_terminal")
            accepted,prior=records[event.step_id]
            if (prior is not None or event.signature!=accepted.signature or event.scope!=accepted.scope or
                event.goal_id!=accepted.goal_id or event.operation!=accepted.operation or event.before!=accepted.before or
                event.expected_after!=accepted.expected_after or event.refs!=accepted.refs or event.cost!=0.):
                raise ValueError("step_terminal_binding_mismatch")
            if event.kind in ("succeeded","mismatch"):
                if event.actual_after is None or (event.actual_after==event.expected_after)!=(event.kind=="succeeded"):
                    raise ValueError("step_terminal_readback_mismatch")
            elif event.actual_after is not None:
                raise ValueError("unverified_step_readback")
            records[event.step_id][1]=event
    unresolved=any(a.scope==scope and a.goal_id==goal and (t is None or t.kind=="unknown")
                   for a,t in records.values())
    return records,frozenset(blocked),spent,unresolved,last


def remaining_plan_resources(journal,authority,goal):
    """Disposable read over caller journal, not another budget/fact store."""
    _,blocked,spent,unresolved,_=_journal(journal,authority.scope,goal.id)
    return max(0.,authority.budget-spent),blocked,unresolved


def execute_step(step_id:str,choice:PlanChoice,current:State,goal:StandingGoal,tools,receipts,
                 authority:PlanAuthority,fixture:PlanFixture,journal:list[StepEvent],*,
                 current_refs,now:int,utility_verified:bool=False,mode:str="plan",max_age:int=30)->StepResult:
    """Recheck current state/permission/choice, reserve, execute one, verify.

    Known mismatch returns verified actual transition observation for next
    caller deliberation. Never runs remaining path automatically. Unknown or
    incomplete reservations quarantine this goal until resolution (not modeled).
    """
    def deny(reason,state="denied"):
        return StepResult(state,reason,None,None,0.)
    with _LOCK:
        refs=tuple(current_refs); tools=tuple(tools); receipts=tuple(receipts)
        if not _label(step_id) or fixture.scope!=authority.scope:
            return deny("step_scope_or_id")
        try:
            actual_before,_,_,_=_admit(current,goal,tools,authority,refs,now,utility_verified,None)
            if not set(choice.refs)<=authority.refs:
                return deny("choice_evidence_withdrawn")
            if choice.status!="select":
                return deny("no_selected_step","wait")
            if choice.operation not in authority.operations:
                return deny("step_operation_withdrawn")
            records,blocked,spent,unresolved,last=_journal(journal,authority.scope,goal.id)
            if now<last:
                return deny("step_time_regression")
            signature=_digest((asdict(choice),actual_before,goal.id,goal.scope))
        except (ValueError,TypeError,OverflowError) as exc:
            return deny(str(exc))
        if step_id in records:
            accepted,terminal=records[step_id]
            if accepted.signature!=signature:
                return deny("step_id_collision")
            if terminal is None:
                return StepResult("unknown","accepted_without_terminal_no_retry",None,None,0.,True)
            return StepResult(terminal.kind,terminal.reason,terminal.actual_after,None,0.,True)
        if unresolved:
            return deny("unresolved_goal_quarantine")
        if (actual_before,choice.operation) in blocked:
            return deny("step_effect_already_attempted")
        if fixture.read_visible()!=actual_before:
            return deny("actual_current_state_changed")
        checked=plan_next(actual_before,goal,tools,receipts,authority,current_refs=refs,now=now,
                          utility_verified=utility_verified,remaining_budget=max(0.,authority.budget-spent),
                          mode=mode,max_age=max_age,blocked_edges=blocked)
        if checked!=choice:
            return deny("current_replan_disagrees")
        a=StepEvent(step_id,signature,authority.scope,goal.id,choice.operation,actual_before,
                    choice.expected_after,None,choice.next_cost,choice.refs,now,"accepted")
        journal.append(a)
        observed=None; receipt=None
        try:
            fixture._apply(step_id,choice.operation)
        except _NoEffect:
            status,reason="failed","fixture_certifies_no_effect"
        except Exception:
            status,reason="unknown","effect_outcome_unknown"
        else:
            try:
                observed=fixture._readback(step_id)
            except Exception:
                status,reason="unknown","independent_readback_unavailable"
            else:
                if observed==choice.expected_after:
                    status,reason="succeeded","independent_readback_matches_transition"
                else:
                    status,reason="mismatch","independent_readback_refutes_transition"
                receipt=TransitionReceipt("effect-"+_digest((authority.scope,step_id,signature))[:32],
                                          authority.scope,actual_before,choice.operation,observed,now,True)
        journal.append(StepEvent(step_id,signature,a.scope,a.goal_id,a.operation,a.before,a.expected_after,
                                 observed,0.,a.refs,now,status,reason))
        return StepResult(status,reason,observed,receipt,a.cost)
