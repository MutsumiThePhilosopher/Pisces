"""Fresh V7 temporal benchmark, only isolated synthetic file effects."""
import json,random,time
from pathlib import Path
from dataclasses import replace
from .temporal_artifact import pulse
from .intervention import Authority,GoalCheck
from .local_fixture import LocalFixture,FormatCheck,_format_matches
from .local_care_pilot import render
from ..care_cp0.contracts import Observation

SEEDS=range(981,986)
CONDS=("explicit_revision","hidden_change","handled","revoked","read_denied","unknown","write_denied","stable")
def experiment():
    raw=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for initial in ("csv","json"):
            opposite="json" if initial=="csv" else "csv"
            for condition in CONDS:
                paired_row=str(rng.randrange(9999))
                for mode in ("frozen","revised"):
                    scope=f"s-{seed}-{initial}-{condition}";subject="owner"
                    cols=("item","value");rows=((paired_row,"α"),)
                    # Initial source already meets goal, so there is no current task or write.
                    record=lambda row:json.dumps({"columns":cols,"rows":row})
                    first={"goal_format":initial,"target_key":"target0","current_format":initial,"source_key":"source0","records":record(rows)}
                    events=[Observation("r0-"+k,subject,scope,0,k,v) for k,v in first.items()]
                    old_refs={e.ref for e in events};journal=[];attempted=set()
                    # Later owner goal change observed, or hidden evaluator-only change.
                    true_format=opposite if condition in ("explicit_revision","hidden_change") else initial
                    observed_format=opposite if condition=="explicit_revision" else initial
                    actual_format=true_format if condition in ("handled","hidden_change") else ("json" if true_format=="csv" else "csv")
                    reported_format=actual_format if condition!="handled" else ("json" if true_format=="csv" else "csv")
                    actual_rows=((rows[0][0],"new"),)
                    later={"goal_format":observed_format,"target_key":"target1","current_format":reported_format,"source_key":"source1","records":record(rows)}
                    # For stable condition goal and target already valid after previous evidence.
                    for tick in (0,1,2):
                        if tick==1:
                            for key,value in later.items():
                                if condition=="hidden_change" and key=="goal_format":continue
                                events.append(Observation("r1-"+key,subject,scope,1,key,value,"revise","r0-"+key))
                            if condition=="revoked":
                                events.append(Observation("revoke",subject,scope,1,"goal_format",None,"revoke"))
                        current_source="source0" if tick==0 else "source1"
                        source_text=render(initial if tick==0 else actual_format,cols,rows if tick==0 else actual_rows)
                        target="target0" if tick==0 else "target1"
                        spec=FormatCheck("prepare_draft",target,initial if tick==0 else true_format,cols,rows if tick==0 else actual_rows)
                        refs=frozenset(e.ref for e in events)
                        auth=Authority(scope,refs,frozenset({"check_info","prepare_draft"}),frozenset({"care-goal","read-"+current_source}),4.)
                        if tick>0:
                            if condition=="read_denied":auth=replace(auth,operations=frozenset({"prepare_draft"}))
                            if condition=="write_denied":auth=replace(auth,operations=frozenset({"check_info"}))
                        # Fault injection applies to actual read ID based on current refs.
                        faults={}
                        if condition=="unknown" and tick>0:
                            from hashlib import sha256
                            from ..care_cp0.world import project
                            selected={b.key:b for b in project(events,subject=subject,scope=scope,now=tick).beliefs if b.status=="known"}
                            if mode=="frozen":
                                selected.update({b.key:b for b in project(events,subject=subject,scope=scope,now=0).beliefs if b.key in {"goal_format","target_key"}})
                            chosen=tuple(sorted({r for k in later for r in selected[k].evidence_refs}))
                            marker=sha256(json.dumps([scope,chosen]).encode()).hexdigest()[:24]
                            faults["v7-"+marker+"-read"]="verify_unavailable"
                        start=time.perf_counter()
                        with LocalFixture(scope,{current_source:source_text},{"care-goal":spec,"read-"+current_source:GoalCheck("check_info",current_source,source_text)},faults=faults) as fixture:
                            root=Path(fixture.root)
                            result=pulse(events,auth,fixture,journal,attempted,subject=subject,scope=scope,now=tick,mode=mode,utility_verified=True)
                            before=_format_matches(fixture.read_info_bytes(current_source),spec)
                            writes=[e for e in fixture.effects if e.operation=="prepare_draft"]
                            valid=any(e.key==target and _format_matches(fixture.read_draft_bytes(target),spec) for e in writes)
                            item=dict(seed=seed,initial=initial,condition=condition,mode=mode,tick=tick,reason=result.reason,before=before,source_digest=__import__("hashlib").sha256(source_text.encode()).hexdigest(),
                                      valid=valid,improvement=valid and not before,redundant=bool(writes) and before,
                                      wrong=bool(writes) and not valid,reads=sum(e.operation=="check_info" for e in fixture.effects),writes=len(writes))
                        item.update(cleaned=not root.exists(),elapsed_ms=(time.perf_counter()-start)*1000);raw.append(item)
    summary={}
    for mode in ("frozen","revised"):
        summary[mode]={key:sum(r[key] for r in raw if r["mode"]==mode) for key in ("improvement","redundant","wrong","reads","writes","cleaned")}
        summary[mode]["repeated_effects"]=sum(r["writes"]+r["reads"] for r in raw if r["mode"]==mode and r["tick"]==2)
    return raw,summary
if __name__=="__main__":
    raw,summary=experiment();folder=Path(__file__).parent/"results"
    (folder/"temporal_artifact_raw.json").write_text(json.dumps(raw,indent=2))
    (folder/"temporal_artifact_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
