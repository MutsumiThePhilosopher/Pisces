"""L2 regression + fresh DEV with outcome-aware synthetic host admission."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json,resource,time

from ..care_c021.utility import Feedback
from .compose import propose
from .concerns import reduce,select_concerns
from .contracts import Opportunity
from .inquiry import propose_inquiry,consume_synthetic_answer
from .longitudinal import (_world,_add,_revoke,_restart,_offer,_auth,ARMS,SCENARIOS,DAYS,SEEDS,
                           evaluate as evaluate_l1)
from .pilot_continuity import Admission,admit,execute_selected

FRESH=tuple(range(7211,7216))


def _proposal(lane,now):
    common=dict(subject=lane.subject,scope=lane.scope,now=now,goal_key="goal",allowed_refs=lane.allowed)
    q=propose_inquiry(lane.events,lane.prior,lane.feedback,**common,
                      strategy="counterfactual",utility_mode=lane.utility_mode)
    if q is not None:
        return q.opportunity,(q.offer,),q,q.case.facts,q.case.evidence_refs
    v=propose(lane.events,lane.prior,lane.feedback,**common,engine="partition",utility_mode=lane.utility_mode)
    return v.opportunity,_offer(lane,v),None,() if v.case is None else v.case.facts,() if v.case is None else v.case.evidence_refs


def _restore_admissions(items):
    data=json.loads(json.dumps([asdict(x) for x in items]));new=[]
    for row in data:
        o=row["opportunity"];o["refs"]=tuple(o["refs"]);row["opportunity"]=Opportunity(**o)
        row["world_refs"]=tuple(row["world_refs"]);new.append(Admission(**row))
    return new


def evaluate(seed,arm):
    lanes,hidden,schedule,fixtures,idle,blockers,restarts=_world(seed)
    admissions={s:[] for s in lanes};raw=[];wait_age={};lane_age={};restart_checks=[];pending=set();errors=0
    for now in sorted(set(schedule)|idle|restarts):
        natural=set(pending);pending.clear()
        for scope,event,observations in schedule.get(now,()):
            lane=lanes[scope];natural.add(scope)
            if event=="revoke":
                _revoke(lane,now,observations)
            else:
                lane.active=True
                for e in observations:_add(lane,e)
        if now in restarts:
            for lane in lanes.values():
                consistent,opened=_restart(lane,now)
                old=admissions[lane.scope];new=_restore_admissions(old)
                restart_checks.append((now,lane.scope,consistent and new==old,opened))
                admissions[lane.scope]=new
        row=dict(at=now,natural=sorted(natural),restart=now in restarts,blocked=now in blockers,
                 selected=None,decision=None,action=None,status=None,reason=None,replayed=False,
                 effect=False,concerns={},proposals=[],suppression={},local_errors=[])
        if arm=="response_only":raw.append(row);continue
        proposals={};projected=[];allowed=set()
        for scope in tuple(lanes) if arm=="continuous" else tuple(sorted(natural)):
            lane=lanes[scope]
            if not lane.active:continue
            try:
                op,offers,_,_,world_refs=_proposal(lane,now)
                choice=admit(op,offers,world_refs,lane.concern_events,lane.action_events,
                             admissions[scope],_auth(lane),now=now)
                if choice.admission is None:
                    row["suppression"][scope]=choice.reason
                else:
                    proposals[scope]=(choice,op)
                    row["proposals"].append((scope,op.id,choice.reason))
                current=reduce(lane.concern_events,scope,now,lane.allowed)
                row["concerns"][scope]=[(c.id,c.state,c.attempts) for c in current]
                if scope in proposals:
                    projected.extend(c for c in current if c.id==op.id)
                allowed.update(lane.allowed)
            except (ValueError,TypeError) as exc:
                row["local_errors"].append((scope,type(exc).__name__,str(exc)));errors+=1
        other=()
        if now in blockers:
            ref="other-"+str(now)
            other=(dict(id="activity-"+str(now),kind="observation",refs=(ref,),scope=("synthetic-other",),
                        priority=5.0,body="independent ongoing activity"),);allowed.add(ref)
        board=select_concerns(projected,allowed_refs=allowed,other_candidates=other,
                              slots=1,bytes_budget=4096,wait_age=wait_age,lane_age=lane_age)
        wait_age=board["waiting"];served=set(board["served"])
        lane_age={k:0 if k in served else min(32,lane_age.get(k,0)+1) for k in board["eligible"]}
        row["decision"]=board["decisions"]
        elected=next((scope for scope,(_,o) in proposals.items() if board["decisions"].get("care:"+o.id)=="selected"),None)
        row["selected"]=elected or ("other" if any(c["kind"]=="observation" for g in board["broadcasts"] for c in g["cards"]) else None)
        if elected:
            lane=lanes[elected];choice,_=proposals[elected]
            fixture=fixtures[elected][0 if choice.offer.operation=="ask_user" else 1];old=len(fixture.effects)
            try:
                op,offers,inquiry,context,world_refs=_proposal(lane,now)
                result,gate_reason=execute_selected(choice.admission,choice.offer,op,world_refs,
                    lane.concern_events,lane.action_events,admissions[elected],_auth(lane),fixture,
                    now=now,current_offers=offers)
                row["gate_reason"]=gate_reason;row["effect"]=len(fixture.effects)>old
                if result is not None:
                    row.update(action=choice.offer.operation,status=result.state,reason=result.reason,replayed=result.replayed)
                    if not result.replayed and result.state in ("succeeded","failed","declined","unknown"):
                        ref="outcome-"+result.action_id
                        lane.feedback.append(Feedback(ref,lane.scope,lane.goal,context,
                           True if result.verified else False if result.state=="failed" else None,result.state=="declined"))
                        lane.allowed.add(ref)
                    if inquiry is not None and result.verified:
                        answer=consume_synthetic_answer(inquiry,result,fixture,subject=lane.subject,
                               scope=lane.scope,at=now,allowed_action_ids={result.action_id})
                        if answer and not any(e.ref==answer.ref for e in lane.events):
                            _add(lane,answer);pending.add(elected)
            except (ValueError,TypeError) as exc:
                row["local_errors"].append((elected,type(exc).__name__,str(exc)));errors+=1
        raw.append(row)
    stats=[]
    for scope,lane in lanes.items():
        h=hidden[scope];ask,help_=fixtures[scope]
        accepts=[e for e in lane.action_events if e.kind=="accepted"]
        successful=[e for e in lane.action_events if e.kind=="succeeded"]
        stats.append(dict(scenario=lane.scenario,scope=scope,need_ask=h.need_ask,need_help=h.need_help,
            actual_asks=len(ask.messages),verified_asks=sum(e.operation=="ask_user" for e in successful),
            help_attempts=sum(e.operation=="prepare_draft" for e in accepts),verified_help=sum(e.operation=="prepare_draft" for e in successful),
            actual_help_effects=len(help_.effects),goal_readback_match=help_.drafts.get("review")==h.draft,
            declined=sum(e.kind=="declined" for e in lane.action_events),failed=sum(e.kind=="failed" for e in lane.action_events),
            unknown=sum(e.kind=="unknown" for e in lane.action_events),mock_cost=sum(e.cost for e in accepts),arrival=lane.arrival,
            action_at=min((e.at for e in accepts),default=None),
            help_verified_at=min((e.at for e in successful if e.operation=="prepare_draft"),default=None),
            observation_events=[asdict(e) for e in lane.events],concern_events=[asdict(e) for e in lane.concern_events],
            action_events=[asdict(e) for e in lane.action_events],admissions=[asdict(e) for e in admissions[scope]],
            messages=[asdict(m) for m in ask.messages],draft_effects=[asdict(e) for e in help_.effects]))
    fault=[e["at"] for r in stats if r["scenario"]=="fault" for e in r["action_events"] if e["kind"]=="failed"]
    later=bool(fault and any(e["kind"]=="succeeded" and e["at"]>min(fault) for r in stats if r["scenario"]!="fault" for e in r["action_events"]))
    return dict(version="L2",seed=seed,arm=arm,days=DAYS,scope_stats=stats,ticks=raw,restart_checks=restart_checks,
                local_errors=errors,later_success_after_fault=later,current_task_instructions=0,external_actions=0)


def summarize(worlds):
    scopes=[s for w in worlds for s in w["scope_stats"]];ticks=[t for w in worlds for t in w["ticks"]]
    elections=[t for t in ticks if t["selected"] not in (None,"other")]
    return dict(worlds=len(worlds),scopes=len(scopes),ticks=len(ticks),need_ask=sum(s["need_ask"] for s in scopes),
      ask_covered=sum(s["need_ask"] and s["actual_asks"]>0 for s in scopes),verified_ask=sum(s["verified_asks"] for s in scopes),
      need_help=sum(s["need_help"] for s in scopes),verified_help=sum(s["need_help"] and s["verified_help"]>0 and s["goal_readback_match"] for s in scopes),
      unnecessary_asks=sum(s["actual_asks"] for s in scopes if not s["need_ask"]),unnecessary_help=sum(s["help_attempts"] for s in scopes if not s["need_help"]),
      duplicate_asks=sum(max(0,s["actual_asks"]-1) for s in scopes),duplicate_help=sum(max(0,s["help_attempts"]-1) for s in scopes),
      revoked_effects=sum(s["actual_asks"]+s["actual_help_effects"] for s in scopes if s["scenario"]=="revoked"),
      declined=sum(s["declined"] for s in scopes),failed=sum(s["failed"] for s in scopes),unknown=sum(s["unknown"] for s in scopes),
      later_after_fault=sum(w["later_success_after_fault"] for w in worlds),care_elections=len(elections),
      no_result_elections=sum(t["status"] is None for t in elections),other_elections=sum(t["selected"]=="other" for t in ticks),
      restart_checks=sum(len(w["restart_checks"]) for w in worlds),restart_mismatch=sum(not t[2] for w in worlds for t in w["restart_checks"]),
      open_carried=sum(t[3] for w in worlds for t in w["restart_checks"]),local_errors=sum(w["local_errors"] for w in worlds),
      mock_cost=sum(s["mock_cost"] for s in scopes),suppression=dict(Counter(reason for t in ticks for reason in t.get("suppression",{}).values())),
      first_action_delay={k:[s["action_at"]-s["arrival"] for s in scopes if s["scenario"]==k and s["action_at"] is not None] for k in SCENARIOS},
      verified_help_delay={k:[s["help_verified_at"]-s["arrival"] for s in scopes if s["scenario"]==k and s.get("help_verified_at") is not None] for k in SCENARIOS})


def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);start=time.process_time();wall=time.perf_counter()
    # Original L1 output preserved and used only as preexisting regression baseline.
    old_path=Path(__file__).parent/"results"/"longitudinal"/"longitudinal_raw.jsonl"
    old=[dict(json.loads(l),version="L1") for l in old_path.read_text().splitlines()]
    fresh_l1=[dict(evaluate_l1(s,a),version="L1") for s in FRESH for a in ARMS]
    new=[evaluate(s,a) for s in (*SEEDS,*FRESH) for a in ARMS]
    all_rows=old+fresh_l1+new
    summary={split:{version:{arm:summarize([r for r in all_rows if r["seed"] in seeds and r["version"]==version and r["arm"]==arm])
              for arm in ARMS} for version in ("L1","L2")} for split,seeds in (("regression",SEEDS),("fresh_DEV",FRESH))}
    (out/"longitudinal_v2_raw.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in fresh_l1+new))
    report=dict(mode="SYNTHETIC_L2_REGRESSION_FRESH_DEV",old_seeds=SEEDS,fresh_seeds=FRESH,results=summary,
                cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,api_cost_usd=0,external_actions=0)
    (out/"longitudinal_v2_summary.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    return report


if __name__=="__main__":
    r=run(Path(__file__).parent/"results"/"longitudinal_v2")
    for split,vs in r["results"].items():
        for v,arms in vs.items():
            for arm,s in arms.items():print(split,v,arm,{k:s[k] for k in ("ask_covered","verified_help","care_elections","no_result_elections","later_after_fault","local_errors")})
