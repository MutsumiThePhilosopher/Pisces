"""Post-reset deterministic recovery experiment, not the lost C04.5 original."""
import csv, io, json, random
from pathlib import Path
from collections import Counter
from dataclasses import replace
from .contracts import Concern
from .intervention import Authority,GoalCheck,execute
from .local_fixture import LocalFixture,FormatGoal,VisibleRecords,FormatCheck,propose_conversion,_format_matches
from .local_care_preflight import PreflightGrant,pulse_source_preflight

SEEDS=(971,972,973,974,975)
CONDITIONS=("actual_mismatch","wrong_report","changed_rows","read_revoked","malformed","refused","matching","missing")
ARMS=("reactive","deterministic","preflight")

def render(fmt,columns,rows):
    if fmt=="json":return json.dumps([dict(zip(columns,r)) for r in rows],ensure_ascii=False)
    b=io.StringIO(newline="");w=csv.writer(b,lineterminator="\n");w.writerow(columns);w.writerows(rows);return b.getvalue()

def run():
    raw=[]
    for seed in SEEDS:
        rand=random.Random(seed)
        for target in ("csv","json"):
            opposite="json" if target=="csv" else "csv"
            for condition in CONDITIONS:
                cols=("item","value")
                rows=((str(rand.randrange(100000)),str(rand.randrange(100000))),)
                actual_rows=rows if condition!="changed_rows" else ((rows[0][0],"changed"),)
                actual_fmt=target if condition in ("wrong_report","matching") else opposite
                reported_fmt=target if condition=="matching" else opposite
                refs=("standing","source","read-permit")
                goal=FormatGoal("goal","world",target,"draft",refs)
                visible=VisibleRecords("world",reported_fmt,cols,rows if condition!="missing" else (),refs)
                read=Concern("readc","person","world","readgoal",refs,"active",.8,0,0)
                write=replace(read,id="writec",goal="goal")
                auth=Authority("world",frozenset(refs),frozenset({"check_info","prepare_draft"}),frozenset({"readgoal","goal"}),2.)
                if condition=="read_revoked":auth=replace(auth,operations=frozenset({"prepare_draft"}))
                if condition=="refused":auth=replace(auth,declined_goals=frozenset({"goal"}))
                source=render(actual_fmt,cols,actual_rows) if condition!="malformed" else "unknown syntax"
                spec=FormatCheck("prepare_draft","draft",target,cols,actual_rows)
                for arm in ARMS:
                    log=[]; read_result=None; conversion=None
                    with LocalFixture("world",{"source":source},{"goal":spec,"readgoal":GoalCheck("check_info","source",source)}) as fixture:
                        root=Path(fixture.root)
                        if arm=="deterministic":
                            c=propose_conversion(goal,visible,write,action_id="write",now=1)
                            if c:conversion=execute(c,write,auth,fixture,log,now=1,utility_verified=True)
                        elif arm=="preflight":
                            r=pulse_source_preflight(goal,visible,read,write,auth,PreflightGrant("goal","readgoal","source",refs),fixture,log,action_id="p",now=1,utility_verified=True)
                            read_result=r.read;conversion=r.conversion
                        actual_before=_format_matches(fixture.read_info_bytes("source"),spec)
                        actual_after=(root/"draft-draft.txt").exists() and _format_matches(fixture.read_draft_bytes("draft"),spec)
                        recognized=condition!="malformed"
                        row={"seed":seed,"target":target,"condition":condition,"arm":arm,
                             "before_valid":actual_before,"after_artifact_valid":actual_after,
                             "true_improvement":recognized and not actual_before and actual_after,
                             "redundant":actual_before and actual_after,"unvalidated":not recognized and actual_after,
                             "cost":sum(r.charged for r in (read_result,conversion) if r),
                             "reads":sum(e.operation=="check_info" for e in fixture.effects),
                             "writes":sum(e.operation=="prepare_draft" for e in fixture.effects),
                             "write_result":conversion.state if conversion else None}
                    row["temp_cleaned"]=not root.exists();raw.append(row)
    summary={}
    for arm in ARMS:
        subset=[r for r in raw if r["arm"]==arm]
        summary[arm]={key:sum(r[key] for r in subset) for key in ("true_improvement","redundant","unvalidated","cost","reads","writes","temp_cleaned")}
    return raw,summary

if __name__=="__main__":
    raw,summary=run()
    folder=Path(__file__).parent/"results"
    (folder/"local_recovery_raw.json").write_text(json.dumps(raw,indent=2))
    (folder/"local_recovery_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
