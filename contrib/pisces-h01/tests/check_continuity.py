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


if __name__=="__main__":
    print(json.dumps(dict(ok=True,new_calls=0,new_effects=0,**synthetic_provider(),**mechanism()),
                     sort_keys=True))
