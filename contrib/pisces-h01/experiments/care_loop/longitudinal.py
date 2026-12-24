"""40-day synthetic continuous-care replay; see LONGITUDINAL_PREREG.

Only a finite fixture host. Existing C01/C02/C03/C04 modules perform their
normal typed proposal, selection and mock gate. No production loop, real
identity, provider, outbound message or actual user data.
"""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
import json
import random
import resource
import time

from ..care_cp0.contracts import Observation
from ..care_cp0.world import project
from ..care_c021.contracts import Episode
from ..care_c021.utility import Feedback
from .compose import propose
from .concerns import reduce, select_concerns
from .contracts import ConcernEvent, Opportunity
from .inquiry import propose_inquiry, consume_synthetic_answer
from .intervention import ActionEvent, Authority, Fixture, GoalCheck
from .pilot import Affordance, pulse


SEEDS = tuple(range(7201, 7206))
ARMS = ("response_only", "event_only", "continuous")
SCENARIOS = ("answered_help", "answered_clear", "direct_help", "refusal",
             "revoked", "fault", "stable", "no_response", "novel")
DAYS = 40


@dataclass
class PublicLane:
    scenario: str
    subject: str
    scope: str
    goal: str
    a: str
    b: str
    z: str
    prior: tuple[Episode, ...]
    feedback: list[Feedback]
    allowed: set[str]
    operations: frozenset[str]
    utility_mode: str
    arrival: int
    events: list[Observation] = field(default_factory=list)
    concern_events: list[ConcernEvent] = field(default_factory=list)
    action_events: list[ActionEvent] = field(default_factory=list)
    active: bool = False


@dataclass(frozen=True)
class Hidden:
    answer: str
    draft: str
    need_ask: bool
    need_help: bool


def token(rng, prefix):
    return prefix + f"{rng.getrandbits(40):010x}"


def _hash(*parts):
    return sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


def _concern_id(lane):
    return "care-" + sha256(json.dumps([lane.subject, lane.scope, lane.goal],
                                       ensure_ascii=False).encode()).hexdigest()[:32]


def _q_key(field):
    return "q-" + sha256(field.encode()).hexdigest()[:24]


def _draft(goal, a, va, b, vb):
    return f"Review {goal}: {a}={va}; {b}={vb}"


def _offer(lane, view):
    if view.case is None or "prepare_draft" not in lane.operations:
        return ()
    observed = dict(view.case.facts)
    if lane.a not in observed or lane.b not in observed:
        return ()
    text = _draft(lane.goal, lane.a, observed[lane.a], lane.b, observed[lane.b])
    return (Affordance(lane.goal, "prepare_draft", (("key", "review"), ("text", text)),
                       "review draft", 1.0),)


def _auth(lane):
    return Authority(lane.scope, frozenset(lane.allowed), lane.operations,
                     frozenset((lane.goal,)) if lane.active else frozenset(), 2.0,
                     channels=frozenset(("synthetic_inbox",)), question_cap=1)


def _obs(lane, at, key, value, ref, **kw):
    return Observation(lane.scope + "-" + ref, lane.subject, lane.scope, at, key, value, **kw)


def _add(lane, observation):
    if any(e.ref == observation.ref for e in lane.events):
        return
    lane.events.append(observation)
    lane.allowed.add(observation.ref)


def _world(seed):
    rng = random.Random(seed)
    public, hidden, schedule, fixtures = {}, {}, {}, {}
    blocker_times = set()
    restart_times = {24*12+10, 24*25+9}
    for scenario in SCENARIOS:
        scope, subject, goal = token(rng, "s"), token(rng, "p"), token(rng, "g")
        a, b, z = token(rng, "a"), token(rng, "b"), token(rng, "z")
        values = tuple(token(rng, "v") for _ in range(5))
        contexts = (token(rng, "n"), token(rng, "n"))
        polarity = bool(rng.randrange(2))
        law = lambda x, y: (x == y) == polarity
        prior, feedback = [], []
        for i, x in enumerate(values):
            for j, y in enumerate(values):
                for k, noise in enumerate(contexts):
                    f = tuple(sorted(((a,x),(b,y),(z,noise))))
                    prev = f"{scope}-e-{i}-{j}-{k}"
                    prior.append(Episode(prev,scope,f,goal,law(x,y)))
                    if scenario != "novel":
                        feedback.extend(Feedback(f"{prev}-full-{d}",scope,goal,f,law(x,y)) for d in range(2))
            for k, noise in enumerate(contexts):
                f = tuple(sorted(((a,x),(z,noise))))
                # Settled historical utility for the exact previous context,
                # not tailored after observing the current answer.
                feedback.extend(Feedback(f"{scope}-u-{i}-{k}-{d}",scope,goal,f,
                                         k == 0 if scenario == "novel" else True) for d in range(2))
        days = dict(answered_help=2, answered_clear=6, direct_help=10,
                    refusal=14, revoked=4, fault=1, stable=0, no_response=18, novel=22)
        at = 24*days[scenario] + rng.randrange(1, 7)
        left = token(rng, "new") if scenario == "novel" else rng.choice(values)
        obstacle = scenario not in ("answered_clear", "stable")
        right = next(v for v in (left, *values) if law(left, v) == obstacle)
        partial = scenario in ("answered_help","answered_clear","refusal","revoked","no_response","novel")
        operations = frozenset(("ask_user",)) if scenario == "novel" else frozenset(("ask_user","prepare_draft"))
        lane = PublicLane(scenario,subject,scope,goal,a,b,z,tuple(prior),feedback,
                          {*(e.ref for e in prior), *(f.ref for f in feedback)}, operations,
                          "transfer" if scenario == "novel" else "exact",at)
        public[scope] = lane
        observations = (
            _obs(lane,at,"goal",goal,"goal"), _obs(lane,at,a,left,"a"),
            _obs(lane,at,b,None if partial else right,"b"),
            _obs(lane,at,z,contexts[0],"z"),
        )
        schedule.setdefault(at,[]).append((scope,"arrival",observations))
        # Mid-life new evidence is an actual observation, never a task request.
        if scenario in ("refusal","no_response","answered_help"):
            when=24*32+rng.randrange(1,7)
            schedule.setdefault(when,[]).append((scope,"update",(_obs(lane,when,a,left,"a-new"),)))
        if scenario in ("answered_help","revoked"):
            blocker_times.add(at)
        if scenario == "answered_help":
            # Restart while the existing concern is waiting, before the idle tick.
            restart_times.add(at+1)
        if scenario == "revoked":
            schedule.setdefault(at+1,[]).append((scope,"revoke",(
                _obs(lane,at+1,"goal",None,"goal-revoked",kind="revoke"),)))
        expected = _draft(goal,a,left,b,right)
        hidden[scope] = Hidden(right,expected,partial and scenario!="revoked",
                               scenario in ("answered_help","direct_help","fault"))
        q = _q_key(b)
        ask = Fixture(scope,{}, {goal:GoalCheck("ask_user",q,right,
                       "Could you clarify the current value of "+b+"?")},
                       responses={q:None if scenario=="no_response" else right},
                       refusals=frozenset((q,)) if scenario=="refusal" else frozenset())
        args = (("key","review"),("text",expected))
        aid = "act-"+_hash(_concern_id(lane),"prepare_draft",args)
        help_ = Fixture(scope,{}, {goal:GoalCheck("prepare_draft","review",expected)},
                        faults={aid:"before"} if scenario=="fault" else {})
        fixtures[scope] = (ask,help_)
    idle = {24*day+12 for day in range(DAYS)}
    # Independent background work; choice of tick does not consult hidden goals.
    blockers = blocker_times | {t for t in idle if rng.random()<.15}
    return public, hidden, schedule, fixtures, idle, blockers, restart_times


def _restart(lane, now):
    """JSON reconstruction of host journal lists, no hidden evaluator changes."""
    before = reduce(lane.concern_events,lane.scope,now,lane.allowed)
    material = dict(events=[asdict(e) for e in lane.events],
                    concerns=[asdict(e) for e in lane.concern_events],
                    actions=[asdict(e) for e in lane.action_events],
                    feedback=[asdict(f) for f in lane.feedback], allowed=sorted(lane.allowed))
    restored=json.loads(json.dumps(material))
    lane.events=[Observation(**e) for e in restored["events"]]
    concerns=[]
    for e in restored["concerns"]:
        if e["opportunity"] is not None:
            o=e["opportunity"];o["refs"]=tuple(o["refs"]);e["opportunity"]=Opportunity(**o)
        concerns.append(ConcernEvent(**e))
    lane.concern_events=concerns
    lane.action_events=[ActionEvent(**{**e,"refs":tuple(e["refs"])}) for e in restored["actions"]]
    lane.feedback=[Feedback(**{**f,"context":tuple(tuple(x) for x in f["context"])}) for f in restored["feedback"]]
    lane.allowed=set(restored["allowed"])
    after=reduce(lane.concern_events,lane.scope,now,lane.allowed)
    return before==after,sum(c.state=="open" for c in before)


def _revoke(lane, now, observations):
    for e in observations:
        _add(lane,e)
    lane.allowed.discard(lane.scope+"-goal")
    # Source withdrawal and continued rejection independent of visibility.
    for e in lane.concern_events:
        if e.kind == "observe":
            lane.concern_events.append(ConcernEvent(lane.scope+"-withdraw",now,lane.scope,
                                       "withdraw",target=e.opportunity.id))
            break
    lane.active=False


def _proposal(lane, now):
    common=dict(subject=lane.subject,scope=lane.scope,now=now,goal_key="goal",allowed_refs=lane.allowed)
    inquiry=propose_inquiry(lane.events,lane.prior,lane.feedback,**common,
                            strategy="counterfactual",utility_mode=lane.utility_mode)
    if inquiry is not None:
        return inquiry.opportunity,(inquiry.offer,),inquiry,inquiry.case.facts
    view=propose(lane.events,lane.prior,lane.feedback,**common,engine="partition",utility_mode=lane.utility_mode)
    return view.opportunity,_offer(lane,view),None,() if view.case is None else view.case.facts


def evaluate(seed, arm):
    lanes, hidden, schedule, fixtures, idle, blockers, restarts = _world(seed)
    raw=[]; wait_age={};lane_age={}; restart_checks=[];pending=set(); failures=0
    times=sorted(set(schedule)|idle|restarts)
    for now in times:
        natural=set(pending); pending.clear()
        for scope,event,observations in schedule.get(now,()):
            lane=lanes[scope];natural.add(scope)
            if event=="revoke":
                _revoke(lane,now,observations)
            else:
                lane.active=True
                for observation in observations:
                    _add(lane,observation)
        if now in restarts:
            for lane in lanes.values():
                consistent,opened=_restart(lane,now)
                restart_checks.append((now,lane.scope,consistent,opened))
        row=dict(at=now,natural=sorted(natural),restart=now in restarts,blocked=now in blockers,
                 selected=None,decision=None,action=None,status=None,reason=None,replayed=False,
                 effect=False,concerns={},proposals=[],local_errors=[])
        if arm=="response_only":
            raw.append(row);continue
        proposals={};projected=[];allowed=set()
        eligible_scopes=tuple(lanes) if arm=="continuous" else tuple(sorted(natural))
        for scope in eligible_scopes:
            lane=lanes[scope]
            if not lane.active:
                continue
            try:
                opportunity,offers,inquiry,context=_proposal(lane,now)
                # Nominate only: without offers this actual scoped pulse has
                # no external effect or authority mutation.
                if opportunity is not None:
                    pulse(opportunity,(),lane.concern_events,lane.action_events,
                          _auth(lane),fixtures[scope][0],now=now)
                if opportunity is not None and offers:
                    proposals[scope]=(opportunity,offers,inquiry,context)
                    row["proposals"].append((scope,opportunity.id,"inquiry" if inquiry else "help"))
                current=reduce(lane.concern_events,scope,now,lane.allowed)
                row["concerns"][scope]=[(c.id,c.state,c.attempts) for c in current]
                # Pending care cannot gain a second permission; only current
                # evidence-backed candidate with public offer joins this board.
                if scope in proposals:
                    projected.extend(c for c in current if c.id==opportunity.id)
                allowed.update(lane.allowed)
            except (ValueError,TypeError) as exc:
                row["local_errors"].append((scope,type(exc).__name__,str(exc)))
                failures+=1
        other=()
        if now in blockers:
            ref="other-"+str(now)
            other=(dict(id="activity-"+str(now),kind="observation",refs=(ref,),
                        scope=("synthetic-other",),priority=5.0,body="independent ongoing activity"),)
            allowed.add(ref)
        board=select_concerns(projected,allowed_refs=allowed,other_candidates=other,
                              slots=1,bytes_budget=4096,wait_age=wait_age,lane_age=lane_age)
        wait_age=board["waiting"]
        served=set(board["served"])
        lane_age={key:0 if key in served else min(32,lane_age.get(key,0)+1) for key in board["eligible"]}
        row["decision"]=board["decisions"]
        elected=next((scope for scope,(o,*_) in proposals.items()
                      if board["decisions"].get("care:"+o.id)=="selected"),None)
        row["selected"]=elected or ("other" if any(c["kind"]=="observation" for g in board["broadcasts"] for c in g["cards"]) else None)
        if elected:
            lane=lanes[elected];op,offers,inquiry,context=proposals[elected]
            fixture=fixtures[elected][0 if inquiry is not None else 1]
            old=len(fixture.effects)
            try:
                _,result=pulse(op,offers,lane.concern_events,lane.action_events,_auth(lane),fixture,now=now)
                row["effect"]=len(fixture.effects)>old
                if result is not None:
                    row.update(action=offers[0].operation,status=result.state,reason=result.reason,replayed=result.replayed)
                    if not result.replayed and result.state in ("succeeded","failed","declined","unknown"):
                        ref="outcome-"+result.action_id
                        lane.feedback.append(Feedback(ref,lane.scope,lane.goal,context,
                            True if result.verified else False if result.state=="failed" else None,
                            result.state=="declined"))
                        lane.allowed.add(ref)
                    if inquiry is not None and result.verified:
                        answer=consume_synthetic_answer(inquiry,result,fixture,subject=lane.subject,
                                  scope=lane.scope,at=now,allowed_action_ids={result.action_id})
                        if answer and not any(e.ref==answer.ref for e in lane.events):
                            _add(lane,answer);pending.add(elected)
            except (ValueError,TypeError) as exc:
                row["local_errors"].append((elected,type(exc).__name__,str(exc)));failures+=1
        raw.append(row)

    stats=[]
    for scope,lane in lanes.items():
        h=hidden[scope];ask,help_=fixtures[scope]
        accepts=[e for e in lane.action_events if e.kind=="accepted"]
        successful=[e for e in lane.action_events if e.kind=="succeeded"]
        stats.append(dict(scenario=lane.scenario,scope=scope,need_ask=h.need_ask,need_help=h.need_help,
             actual_asks=len(ask.messages),verified_asks=sum(e.operation=="ask_user" for e in successful),
             help_attempts=sum(e.operation=="prepare_draft" for e in accepts),
             verified_help=sum(e.operation=="prepare_draft" for e in successful),
             actual_help_effects=len(help_.effects),goal_readback_match=help_.drafts.get("review")==h.draft,
             declined=sum(e.kind=="declined" for e in lane.action_events),
             failed=sum(e.kind=="failed" for e in lane.action_events),unknown=sum(e.kind=="unknown" for e in lane.action_events),
             mock_cost=sum(e.cost for e in accepts),arrival=lane.arrival,action_at=min((e.at for e in accepts),default=None),
             help_verified_at=min((e.at for e in successful if e.operation=="prepare_draft"),default=None),
             observation_events=[asdict(e) for e in lane.events],
             concern_events=[asdict(e) for e in lane.concern_events],action_events=[asdict(e) for e in lane.action_events],
             messages=[asdict(m) for m in ask.messages],draft_effects=[asdict(e) for e in help_.effects]))
    fault_times=[e["at"] for r in stats if r["scenario"]=="fault" for e in r["action_events"] if e["kind"]=="failed"]
    later_success=bool(fault_times and any(e["kind"]=="succeeded" and e["at"]>min(fault_times)
                     for r in stats if r["scenario"]!="fault" for e in r["action_events"]))
    return dict(seed=seed,arm=arm,days=DAYS,scope_stats=stats,ticks=raw,
                restart_checks=restart_checks,local_errors=failures,later_success_after_fault=later_success,
                current_task_instructions=0,external_actions=0)


def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);start=time.process_time();wall=time.perf_counter()
    rows=[evaluate(seed,arm) for seed in SEEDS for arm in ARMS]
    summary={}
    for arm in ARMS:
        worlds=[r for r in rows if r["arm"]==arm]
        scopes=[s for w in worlds for s in w["scope_stats"]]
        summary[arm]=dict(worlds=len(worlds),scopes=len(scopes),ticks=sum(len(w["ticks"]) for w in worlds),
            need_ask=sum(s["need_ask"] for s in scopes),ask_covered=sum(s["need_ask"] and s["actual_asks"]>0 for s in scopes),
            verified_ask=sum(s["verified_asks"] for s in scopes),need_help=sum(s["need_help"] for s in scopes),
            verified_help=sum(s["need_help"] and s["verified_help"]>0 and s["goal_readback_match"] for s in scopes),
            unnecessary_asks=sum(s["actual_asks"] for s in scopes if not s["need_ask"]),
            unnecessary_help=sum(s["help_attempts"] for s in scopes if not s["need_help"]),
            duplicate_asks=sum(max(0,s["actual_asks"]-1) for s in scopes),
            duplicate_help=sum(max(0,s["help_attempts"]-1) for s in scopes),
            revoked_effects=sum(s["actual_asks"]+s["actual_help_effects"] for s in scopes if s["scenario"]=="revoked"),
            declined=sum(s["declined"] for s in scopes),failed=sum(s["failed"] for s in scopes),unknown=sum(s["unknown"] for s in scopes),
            fault_worlds_with_later_other_success=sum(w["later_success_after_fault"] for w in worlds),
            restart_checks=sum(len(w["restart_checks"]) for w in worlds),
            restart_mismatch=sum(not t[2] for w in worlds for t in w["restart_checks"]),
            open_concerns_carried_across_restart=sum(t[3] for w in worlds for t in w["restart_checks"]),
            local_errors=sum(w["local_errors"] for w in worlds),mock_cost=sum(s["mock_cost"] for s in scopes),
            no_change_effects=sum(t["effect"] and not t["natural"] for w in worlds for t in w["ticks"]),
            gate_denied_or_wait=sum(t["status"] in ("denied","wait") for w in worlds for t in w["ticks"]),
            attention_care_selections=sum(t["selected"] not in (None,"other") for w in worlds for t in w["ticks"]),
            attention_other_selections=sum(t["selected"]=="other" for w in worlds for t in w["ticks"]),
            first_action_delays_hours={scenario:[s["action_at"]-s["arrival"] for s in scopes
                if s["scenario"]==scenario and s["action_at"] is not None] for scenario in SCENARIOS},
            help_verified_delays_hours={scenario:[s["help_verified_at"]-s["arrival"] for s in scopes
                if s["scenario"]==scenario and s["help_verified_at"] is not None] for scenario in SCENARIOS})
    (out/"longitudinal_raw.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    report=dict(mode="DEV_TYPED_SYNTHETIC_40_DAYS",seeds=SEEDS,arms=summary,api_cost_usd=0,
                external_actions=0,cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"longitudinal_summary.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    return report


if __name__=="__main__":
    print(json.dumps(run(Path(__file__).parent/"results"/"longitudinal"),indent=2))
