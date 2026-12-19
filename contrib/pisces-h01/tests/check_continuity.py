"""Recalculate the public continuity measurements. Reads only synthetic evidence."""
from pathlib import Path
import hashlib
import json
import re
import sys

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"migration"
sys.dont_write_bytecode=True
sys.path.insert(0,str(BASE))
from pisces_h01.codec import require
from pisces_h01.continuity.providers.tariff import estimates


def read(name):
    path=DATA/(name+".json")
    require(path.resolve(strict=True)==path,"evidence_path")
    return json.loads(path.read_bytes())


def synthetic_provider():
    trial=read("deepseek-synthetic")
    require(trial["external"] and trial["synthetic"] and trial["status"]=="PASS" and
            not trial["provider_hard_cap"] and trial["billed"] is None and
            0<trial["elapsed_ms"]<=trial["max_seconds"]*1000,"synthetic_only")
    require([x["mode"] for x in trial["tests"]]==["tools","text"],"paired_modes")
    require(hashlib.sha256((BASE/"sandbox/deep_trial.py").read_bytes()).hexdigest()==
            trial["runner_sha256"],"runner_change")
    wires=set()
    price=0
    for trial_arm in trial["tests"]:
        calls=trial_arm["calls"]
        tool=trial_arm["mode"]=="tools"
        outcome=trial_arm["result"]
        require(not trial_arm["simulated"] and trial_arm["stream"]==tool and
                outcome["first_used"] and outcome["pair_used"] and outcome["stopped"] and
                not outcome["code"] and outcome["finish"]=="local_final" and not outcome["unknown"]
                and outcome["tools"]==int(tool) and outcome["units"]==len(calls)==3,"observed_action")
        for i,c in enumerate(calls):
            u=c["usage"]
            seen=c["history"]
            prior_calls=sum(row["actions"] for row in calls[:i])
            require(c["number"]==i+1 and c["request_effort"]=="max" and c["effort_basis"]=="request_ack"
                    and c["first_byte_ms"] is None and c["http"]==200 and
                    c["finish"]==("tool_calls" if tool and not i else "stop"),"dispatch")
            require(seen["assistants"]==i and seen["opaque"]==i*int(tool) and
                    seen["feedback"]==prior_calls and seen["toolless"]==i-prior_calls and
                    c["actions"]==int(tool and not i),"actual_history")
            require(u["in_tok"]==u["cached"]+u["uncached"] and 0<=u["think_tok"]<=u["out_tok"]<=4096
                    and c["dispatch_to_end_ms"]>0 and 0<c["request_bytes"]<=65536,"meter")
            require(estimates(trial_arm["model"],u)==[c["estimated_offpeak_micro_cny"],
                    c["estimated_peak_micro_cny"]],"tariff")
            w=c["wire_sha256"]
            require(re.fullmatch(r"[0-9a-f]{64}",w) and w not in wires,"request_hash")
            wires.add(w)
            price+=c["estimated_peak_micro_cny"]
        for k,v in trial_arm["totals"].items():
            require(sum(x[k] if k in x else x["usage"][k] for x in calls)==v,"arm_total")
    require(0<price<=trial["max_micro_cny"] and len(wires)<=trial["max_calls"],"study_scope")
    return dict(synthetic_flash_calls=len(wires),combined_peak_micro_cny=price)


def mechanism():
    row=read("native-continuity")
    reqs=row["requests"]
    require(row["simulated"] and len(reqs)==row["calls"] and row["max_compute"]==1 and
            row["inbox"]>30 and reqs[0]["thread"]==reqs[-1]["thread"]==row["thread"] and
            row["started"]<row["other_started"]<=row["received"]<row["other_returned"]<=row["claim"]<
            row["submit"]<=row["simulated_end"]<row["first_end"]<row["resumed"],"native_order")
    follow=read("two-stage")
    require(follow["transport"]=="simulated" and follow["provider"]=="synthetic" and follow["native"]
            and follow["peak"]==1 and follow["changed"] and len(set(follow["replies"]))==2 and
            not follow["earlier_input_had_marker"] and follow["later_input_had_marker"] and
            follow["first"]<follow["research"]<follow["observation"]<follow["detail"]<
            follow["second_receipt"],"message_order")
    a,b=read("board-on"),read("board-off")
    require(a["synthetic"] and b["synthetic"] and a["observed_hash"]==b["observed_hash"]==a["written_hash"]
            and not b["written_hash"] and not b["consumers"] and a["flags"]["broadcast"] and
            not b["flags"]["broadcast"] and a["linked_state"]=="runnable" and b["linked_state"]=="dormant"
            and {x["consumer"] for x in a["consumers"]}=={"expectation","association"},"board_ablation")
    seal=read("sealed-conversation")
    x=seal["operator"]
    require(seal["model"]==seal["transport"]=="simulated" and seal["unchanged_guard"]
            and seal["unchanged_prefix"] and seal["rejected_missing_receipt"] and
            x["replay_matches"] and not x["automatic_resume"] and x["stopped"] and
            not any(x["pending"].values()) and x["new_checkpoints"]==1 and
            x["simulated"]==seal["provider_proofs"] and x["mail"]["proof"]==seal["posts"] and
            not x["mail"]["sent"] and x["mail"]["simulated"]==4,"single_checkpoint")
    return dict(synthetic_interleaving=True,confirmed_simulated_posts=x["mail"]["simulated"],
                matched_consumers=len(a["consumers"]))


def handoff():
    checks=read("checks22")
    require(not checks["external"] and checks["provider"]=="synthetic" and checks["exit"]==0 and
            checks["run"]==len(checks["passed"]) and
            set(checks["artifacts"])=={"synthetic-terra-inputs.json","synthetic-handoff.json","transfer-pair.json"}
            and all(hashlib.sha256((DATA/k).read_bytes()).hexdigest()==v
                    for k,v in checks["artifacts"].items()),"synthetic_wire_evidence")
    item=read("synthetic-handoff")
    question,answer=item["question"],item["answer"]
    before=json.dumps(item["reply_input"])
    require(item["slack"]==item["peer"]=="simulated" and item["native"] and
            not item["external"] and item["replay_matches"] and item["complete_presentation"]
            and item["simulated_posts"]==item["autonomous_calls"]==1
            and question in before and answer not in before,"reply_direction")
    body=item["autonomous_input"]
    tag,final=json.loads(body["messages"][-1]["content"])["input"][-1]["content"].split("\n",1)
    state=json.loads(final)
    pair,=state["paired_feedback"]["recent"]
    part,=pair["parts"]
    require(tag=="[Pisces continuity data]" and state["role"]=="monolith"
            and pair["received"]==question and part["text"]==answer and part["state"]=="simulated"
            and item["file_value"]==question.split()[-1]+answer.split()[-1]
            and body["reasoning_effort"]==state["conditions"]["effort"]=="max" and
            body["max_tokens"]==state["conditions"]["receive"],"cross_boundary")
    other=read("synthetic-terra-inputs")
    require(other["simulated"] and not other["external"] and len(other["prompts"])==2,
            "terra_pair")
    for packet in other["prompts"]:
        conditions=json.loads(packet["input"][-1]["content"].split("\n",1)[1])["conditions"]
        require(conditions["inactivity_ms"]==300000 and conditions["effort"]=="max" and
                str(conditions["receive"])+" output tokens" in packet["system"],"terra_limits")
    text=json.dumps([item,other]).lower()
    for value in ("one function for this wakeup","do not do two","single thought","concise findings",
                  "concise conclusion","reasoning_content","/tmp/","/workspace/","authorization: bearer"):
        require(value not in text,"rendered_scope")
    return dict(rendered_autonomous=3,reply_changed_native_file=True)


def transfer():
    from pisces_h01.codec import hashed
    pair=read("transfer-pair")
    require(pair["peers"]=="simulated" and pair["concurrency"]==1 and pair["native"] and
            not pair["external"] and pair["provider_billing"] is None and
            pair["requests_per_arm"]==5 and re.fullmatch("[0-9a-f]{20}",pair["seed"]) and
            [r["arm"] for r in pair["arms"]]==["X2","X3"],"transfer_scope")
    for arm in pair["arms"]:
        full=arm["arm"]=="X2"
        require([x["target"] for x in arm["observed"]]==["deepseek","codex"],"both_directions")
        for row in arm["observed"]:
            values=[hashlib.sha256(("/".join((pair["seed"],row["target"],str(n)))).encode("ascii")
                    ).hexdigest()[:20] for n in range(2)]
            require(row["material_hash"]==hashed(values) and row["retained"]==full
                    and row["action_value_hash"]==hashed(values[1] if full else "unresolved") and
                    not row["probe_acted"] and row["transfer_to_effect_ms"]>=row["probe_ms"]>=0
                    and len(row["simulated_usage"])==2,"ablation_effect")
    return dict(transfer_arms=2,real_behavior_verified=False)


def recovery():
    denied,controller,prior=map(read,("tool-denial","period-refusal","review-legacy"))
    require(denied["simulated_provider"] and not denied["network"] and denied["real_sandbox"] and
        denied["blocked_effects"]==denied["unknown"]==denied["worker_rc"]==0 and
        denied["receipt_rc"]==125 and denied["real_write"]==denied["observed"] and
        denied["replay_matches"] and denied["terminal"]=="local_final","denial")
    require(controller["first_effects"]==0 and controller["next_effects"]==1 and
        controller["calls"]==3 and controller["tool_history"]==[0,1,2] and
        controller["results"]==[["sandbox_job",125],["sandbox_job",0]] and
        controller["remote_peers"]=="synthetic" and controller["stage_absent"] and
        controller["single_use_workers"] and not controller["external"] and
        not any(controller["pending"].values()) and controller["replay_matches"] and
        controller["original_unchanged"],"corrected_action")
    require(not prior["ok"] and not prior["external"] and not prior["automatic_resume"]
        and prior["direct_reopen_refused"] and prior["simulated_provider"] and prior["worker_rc"]==0
        and prior["reason"]==denied["reason"]=="protected_name" and prior["relay"]==["unverified_tool"]
        and prior["previous_terminal"]=="segment_failed" and prior["new_calls"]==prior["new_effects"]==0
        and prior["replay_matches"] and prior["review_replayed"],"immutable_failure")
    controls=read("controlled-termination")
    for name,reason in (("halt","stop"),("drain","drain"),("format","segment_failed")):
        x=controls[name]
        closed=x["result"]
        require(x["blocked_reuse"] and x["owner_scope"]=="synthetic" and closed["replay_matches"] and
                not closed["external"] and closed["reason"]==reason and not closed["automatic_resume"]
                and closed["ok"]==(reason=="drain"),"end_scope")
    return dict(old_failure_preserved=True,stage_correction=True)


def clock_boundaries():
    data=read("time-gap")
    gap=data["offline"]
    require(gap["epochs"]==3 and gap["same_thread"] and gap["synthetic_clock"] and
            not gap["external"] and not gap["partial_used"] and gap["correction_used"] and
            gap["forward_ms"]>1000 and gap["reverse_ms"]<0 and
            gap["coverage"]==["unknown","unknown"] and gap["real_actions"]==1 and
            gap["history"]==["expired_unobserved","verified"] and gap["replay_matches"],
            "gap_is_not_evidence")
    bad,good=data["before"],data["after"]
    require(bad["exit"]==1 and bad["failed"] in good["passed"] and good["exit"]==0
            and good["run"]==len(good["passed"]) and len([x for x in good["passed"]
            if "test_clock_boundaries." in x])==3,"expiry_fix")
    return dict(clock_expiry_latched=True,unobserved_then_verified=True)


def exercise():
    r=read("foreground-rehearsal")
    old=r["shadow"]
    state=r["status"]
    admission=r["admission"]
    back=r["handback"]
    require(not old["may_start"] and old["actions"]==old["mutations"]==old["deliveries"]==old["compute"]==0
            and admission["new_checkpoints"]==1 and not any(admission["pending"].values())
            and admission["simulated"]==r["replay"]["units"]==state["metered"]==state["reserved"]
            and admission["executions"]==r["replay"]["actions"] and not state["unresolved"] and
            not admission["external"] and admission["charged"]==admission["provider_turns"]==0
            and state["archived"] and not state["active"] and r["replay"]["replay_matches"]
            and all(x["exit"]==0 for x in r["commands"].values()),"foreground")
    require(back["mode"]=="off" and back["ok"] and back["stopped"] and not back["automatic_resume"] and
            back["new_calls"]==back["new_effects"]==0 and back["replay_matches"] and
            state["messages"]["visible_posts"]==state["messages"]["simulated"]==4 and
            not state["messages"]["delivered"],"return_off")
    checks=read("checks21")
    require(r["commit"]==checks["gates"]["commit"] and not any(checks["gates"]["codes"].values())
            and all(checks["browser"][k] for k in ("denied","revoked","refusal_binding","role_limits",
                    "manual_lock","reloaded","prior_attachment","literal_markup")),"ui")
    ubuntu,cloud,base=map(read,("native-ubuntu20","native-cloud20","h00-cloud"))
    require(ubuntu["verified"] and ubuntu["sha"]==cloud["sha"] and ubuntu["tree"]==cloud["tree"] and
            ubuntu["children"] and not cloud["children"] and ubuntu["failed"]==ubuntu["rc"]==0 and
            cloud["rc"]==base["rc"]==1 and cloud["failed_scripts"]==base["failed_scripts"] and
            {r["name"] for r in ubuntu["tests"]}=={r["name"] for r in cloud["tests"]},"environments")
    return dict(verified_return=True,ubuntu_exit=ubuntu["rc"],cloud_exit=cloud["rc"])


if __name__=="__main__":
    print(json.dumps(dict(ok=True,new_calls=0,new_effects=0,**synthetic_provider(),**mechanism(),
                          **handoff(),**transfer(),**recovery(),**exercise(),**clock_boundaries()),
                     sort_keys=True))
