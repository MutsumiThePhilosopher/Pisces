"""Three *offline model* decisions on a new, isolated identity.

The optional deployment check obtains only the fixed, public feeds. The
model double never sees a filename, environment variable or expected
measurement. Commands depend on the actual prompts and tool feedback.
"""
from pathlib import Path
import json
import os
import runpy
import secrets
import shlex
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE/"tests")]
from choices import data, call
from pisces_h01 import snapshots, web
from pisces_h01.codec import hashed, one, require
from sandbox import night_review, vault


def decision(messages, seen):
    block=data(messages[0]["content"])
    offer=block["library"]
    # Count distinct offers actually observed by this synthetic reader.
    # A follow-up call on the same prompt must not advance the feed sample.
    seen.add(offer["ref"])
    require("edition" not in offer and offer["draft_status"]==(
        "first_listing" if len(seen)==1 else "unchanged_since_first_listing"),"draft_status")
    prior=next((x for x in block["candidates"] if x["kind"]=="prediction_error"
                and x["data"]["target"].get("topic")==snapshots.TOPIC),None)
    idle="traj append --field type=idle --field source=monolith --field content=idle\nFINAL='No follow-up.'"
    if not offer["public_sources"]:
        return idle, "idle"
    source=one(offer["public_sources"][0],web.SOURCES)
    def commit(probabilities):
        prediction=dict(target=dict(matcher="event/v1",topic=snapshots.TOPIC,object=source),
                        outcomes=["changed","same"],probabilities=probabilities,horizon_ms=1200000)
        refs=[block["selection"]]
        if prior:
            refs.append(prior["refs"][0])
        return (call("predict register",dict(op="register",data=prediction,refs=refs))+
                " || exit 36\nFINAL='Registered before the next report.'")
    if len(seen)==1:
        return commit([.9,.1]),"forecast"
    if prior and len(seen)==2:
        source=one(prior["data"]["target"]["object"],web.SOURCES)
        if len(messages)==1:
            return ("pisces-h01 web compare "+shlex.quote(source)+" || exit 37\n"
                    "pisces-h01 web list || exit 38"), "compare"
        response=messages[-1]["content"]
        require('"subject":"normalized_report_only"' in response and
                '"source":"'+source+'"' in response,"measurement_not_returned")
        if '"status":"same"' in response:
            return commit([.2,.8]),"forecast_after_comparison"
        if '"status":"changed"' in response:
            return commit([.8,.2]),"forecast_after_comparison"
    return idle,"idle"


def run(slot, source, *, telemetry):
    session=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
    probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
    launch,model=session["launch"],session["model"]
    records,answers=[],[]
    seen=set()
    def offline(auth,_,prompt):
        require(auth is None and "H01 queries and proposals:" in prompt["messages"][0]["content"],
                "unexpected_model_request")
        code,action=decision(prompt["messages"],seen)
        block=data(prompt["messages"][0]["content"])
        answers.append(dict(edition=len(seen),choice=action,
                            prompt_sha256=hashed(prompt),commands_sha256=hashed(code),
                            candidates=[item["kind"] for item in block["candidates"]]))
        fence=chr(96)*3
        return 0,model.decode(dict(response=fence+"bash\n"+code+"\n"+fence,
                                    usage=dict(in_tok=16,out_tok=14,think_tok=0)),prompt["max_output"])
    present=[]
    with patch.dict(launch.__globals__,turn=offline):
        for index in range(1,4):
            items=source(index)
            present.append(dict(edition=index,sources=[snapshots.describe(x) for x in items]))
            require(items and not any(x["source"]=="science" for x in items),"no_numeric_source")
            report={}
            with vault.locked(str(slot),model.SIMULATED,index==1):
                launch(None,probe,report,wake=(str(slot),index,"Isolated comparison." if index==1 else None,items))
            x=report["result"]
            require(report["simulated"] and report["provider_turns"]==0 and x["complete"]
                    and x["ledger_matches"] and x["replay_matches"] and x["paused"] and not x["sent_external"]
                    and x["shell_exits"] and not any(x["shell_exits"]),"incomplete_step")
            records.append(dict(state="completed",checkpoint=index,counts=x["counts"],
                                shell_exits=x["shell_exits"],reserved=x["calls"],unmetered=0,
                                web_reads=len(items),**x["usage"]))
    proof=night_review.inspect(str(slot),records)
    require(proof["web_snapshots"]==sum(len(e["sources"]) for e in present),"snapshots")
    return dict(model="offline",real_calls=0,telemetry=telemetry,observed=present,
                responses=answers,pulses=records,independent=proof)


def public():
    # The unprivileged reader, fixed URLs, stock adapter and isolated native
    # shell are identical to the normal grant. No operator data are inputs.
    require(sys.argv[1:]==["--allow-public"] and sys.flags.isolated and __debug__,"usage")
    path=BASE.parents[1]
    version=json.loads((path/"H01-RELEASE.json").read_bytes())["commit"]
    subprocess.run([BASE/"deploy/install","--verify",str(path),"--commit",version],check=True,
                   stdout=subprocess.DEVNULL)
    if os.geteuid()==0:
        runpy.run_path(str(BASE/"deploy/sealed-lab"))["verify"]()
    reader=runpy.run_path(str(BASE/"deploy/pisces-wake"))["public_read"]
    with tempfile.TemporaryDirectory() as tmp:
        slot="public-check-"+secrets.token_hex(6) if os.geteuid()==0 else str(Path(tmp).resolve()/"check")
        print("Isolated offline check",slot,file=sys.stderr)
        result=run(slot,lambda _:reader(False),telemetry="public_https")
    result["release"]=version
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    os.umask(0o077)
    public()
