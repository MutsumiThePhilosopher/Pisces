"""Cross-release offline recovery. Old and new supervisors use separate interpreters.

The public repository must contain the pinned commit. Only files exported
from that commit (never the caller's working tree) run in the old process.
No network grant, login, QQ, actual identity or external messages.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

LEGACY = "2e9965bc05c24793cf6a18f1cc248f8e26979913"
TREE = "a694f812f1467c2e9a2ceced571f92775d373dc5"
BASE = Path(__file__).resolve().parents[1]


def export(repo, workspace):
    def git(*args):
        return subprocess.check_output(["git","--no-replace-objects","-C",repo,*args],
            env=dict(PATH="/usr/bin:/bin", GIT_CONFIG_GLOBAL="/dev/null",
                     GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1"), text=True).strip()
    if git("rev-parse","--verify",LEGACY+"^{tree}") != TREE:
        raise ValueError("unexpected historical tree")
    archive=workspace/"old.tar"
    git("archive","--format=tar","--output",archive,LEGACY)
    folder=workspace/"legacy"
    folder.mkdir()
    with tarfile.open(archive,"r") as tf:
        tf.extractall(folder,filter="data")
    return folder/"contrib/pisces-h01"


def segment(source, slot, timing, phase):
    """Charge real elapsed time. The only accelerated time is between pulses."""
    sys.path.insert(0,str(source))
    from pisces_h01 import native_model
    from pisces_h01.codec import Fault, require
    from sandbox import interval, vault
    from sandbox.native import BASE as imported
    require(imported==source and os.geteuid()>0, "source")
    start,origin,gaps=timing
    def elapsed():
        return time.monotonic()-origin+gaps
    def now():
        return start+elapsed()
    def advance(duration):
        nonlocal gaps
        gaps+=duration
    path=Path(slot)
    folder=path.with_suffix(".interval")
    end=start+11*interval.INTERVAL+interval.WINDOW+20
    first=phase==0
    plan=(interval.create(folder,end,False,False,start=start) if first else interval.slots(start,end))
    before=0 if first else interval.state(folder)["started"]
    prior={} if first else {p:p.read_bytes() for p in [path/"guard",*folder.iterdir()]}
    def digest(p):
        return hashlib.sha256(p.read_bytes()).digest()
    files={} if first else {p:digest(p) for p in (path/"checkpoints").rglob("*")
                              if p.is_file() and not p.is_symlink()}
    wake=runpy.run_path(str(source/"deploy/pisces-wake"))["wake"]
    provider=runpy.run_path(str(source/"deploy/chatgpt-session"))
    def fetch(p):
        return provider if Path(p).name=="chatgpt-session" else runpy.run_path(str(p))
    lost=[]
    trace=[]
    def model(auth,probe,prompt):
        require(auth is None,"offline_only")
        label=native_model.task_hint(prompt)
        trace.append(label)
        if phase<2 and (label=="recap" or lost):
            lost.append(label)
            raise Fault("provider_network")
        return provider["turn"](auth,probe,prompt)
    def step(i,g):
        return wake(slot,i==1,False,"Synthetic notes" if i==1 else None,False,
                    authorize=lambda:g.authorize(285),before_turn=g.reserve)
    def resume(g):
        from sandbox import recovery
        return recovery.prepare(slot,g,False,before,end,False,False,commit=True)
    grant=interval.Grant(folder,clock=now,elapsed=elapsed)
    with patch.dict(wake.__globals__,runpy=SimpleNamespace(run_path=fetch),
                    time=SimpleNamespace(time=now)), patch.dict(provider["launch"].__globals__,turn=model):
        result=grant.run(plan,step,wait=advance,**({} if first else {"recover":resume}))
    require(result["started"]>before and result["submitted"]==0 and not result["running"]
            and not result["external_messaging"], "unexpected_control_state")
    require(all(p.read_bytes()==b for p,b in prior.items())
            and all(digest(p)==b for p,b in files.items()), "prefix_changed")
    if phase<2:
        require(len(lost)>=2 and lost[0]=="recap" and result["last"]["state"]=="failed"
                and result["last"]["controller"]["category"]=="ledger"
                and (path/"incomplete").is_file(), "no_ledger_interruption")
    return dict(timing=(start,origin,gaps),started=result["started"],reserved=result["reserved"],
                lost=len(lost),attempts=len(trace),checkpoints=vault.generation(path/"checkpoints"))


def run(repo):
    if not os.geteuid():
        raise ValueError("run as an unprivileged user")
    sys.path.insert(0,str(BASE))
    from pisces_h01.codec import require
    from sandbox import interval, night_review
    with tempfile.TemporaryDirectory() as test:
        temp=Path(test).resolve()
        source=export(repo,temp)
        slot=str(temp/"test")
        timing=(int(time.time()),time.monotonic(),0)
        code=("import sys,runpy,pathlib,json; "
              "f=runpy.run_path(sys.argv[1])['segment']; "
              "print(json.dumps(f(pathlib.Path(sys.argv[2]),sys.argv[3],json.loads(sys.argv[4]),0)))")
        raw=subprocess.check_output([sys.executable,"-IB","-c",code,__file__,source,slot,json.dumps(timing)],
                                    cwd=temp,timeout=420)
        old=json.loads(raw)
        again=segment(BASE,slot,old["timing"],1)
        done=segment(BASE,slot,again["timing"],2)
        totals=night_review.review(slot,True)
        attempts=sum(q["attempts"] for q in (old,again,done))
        loss=old["lost"]+again["lost"]
        plan=interval.slots(totals["start"],totals["until"])
        require(totals["verified"] and totals["closed"] and not totals["running"]
                and totals["unsuccessful"]==2 and totals["partial"]==0
                and all(q["state"]=="failed" for q in (totals["history"][x["started"]-1] for x in (old,again)))
                and totals["checkpoints"]==totals["completed"]==len(plan)-2==done["checkpoints"]
                and totals["reserved"]==attempts==totals["reconciled"]["metered"]+loss
                and totals["submitted"]==0 and attempted_schedule(totals)==plan, "upgrade_accounting")
        # A separate, explicit local request after the final close also has
        # to recognize the two preserved failures and the original identity.
        folder=Path(slot).with_suffix(".interval")
        frozen={p:p.read_bytes() for p in folder.iterdir()}
        reply=json.loads(subprocess.check_output([BASE/"deploy/local-run","--offline-dialog",slot],
                        input=b'{"text":"Synthetic continuation."}',timeout=160))
        result=reply["result"]
        after=night_review.review(slot,True)
        require(not reply["provider_turns"] and reply["mode"]=="offline_dialog"
                and result["decision"]=="replied" and not result["sent_external"]
                and all(result[k] for k in ("replay_matches","ledger_matches","stopped","paused","drained"))
                and after["verified"] and after["closed"] and not after["running"]
                and after["history"]==totals["history"] and after["reserved"]==attempts
                and after["reconciled"]["dialogs"]==1 and after["reconciled"]["dialog_calls"]==result["calls"]
                and {p:p.read_bytes() for p in folder.iterdir()}==frozen,"post_close_dialog")
        return dict(legacy=LEGACY,legacy_tree=TREE,separate_interpreter=True,
                    independent_dialog=True,dialog_calls=result["calls"],
                    started=totals["started"],completed=totals["completed"],
                    failed_indices=[old["started"],again["started"]],attempts=attempts,
                    offline_provider_errors=loss,verified=True,originals_unchanged=True,submitted=0)


def attempted_schedule(totals):
    return [entry["utc"] for entry in totals["history"]]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkout",type=Path,required=True)
    print(json.dumps(run(parser.parse_args().old_checkout),sort_keys=True))
