"""Anonymous decisions, then scoring and threshold selection in the referee."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from chapter_blind import BASE,worker
from chapter_grade import grade,select
from chapter_memory import WIDTH,BYTES,unpack
from chapter_questions import prepare
from chapter_source import SPEC
from . import hearing_answer,hearing_record,hearing_worker
from .hearing import digest
from .hearing_corpus import EXTRA


ARMS = (*hearing_worker.MODES,"recent","reversed","other","empty")
MODALITIES = ("reference","audio")


def decision(root):
    cmd = worker(root,"chapter_answer","answer")
    cmd = cmd[:cmd.index("--")]
    i = cmd.index("/semantic")
    del cmd[i-2:i+1]
    cmd.extend(["--ro-bind",Path(hearing_answer.__file__),"/worker/hearing_answer.py"])
    return cmd+["--","/venv/bin/python","-I","-B","-c",
                "import sys;sys.path.insert(0,'/worker');from hearing_answer import main;main()"]


def intervene(current,other,arm):
    if arm not in ARMS:
        raise ValueError("unknown condition")
    if arm=="empty":
        return bytes(BYTES)
    wire = other["bound"] if arm=="other" else current["bound" if arm=="reversed" else arm]
    state = base64.b64decode(wire,validate=True)
    n = len(unpack(state))
    if arm!="reversed":
        return state
    step = WIDTH//8
    pieces = [state[1+i*step:1+(i+1)*step] for i in range(n)]
    return (state[:1]+b"".join(reversed(pieces))).ljust(BYTES,b"\0")


def isolated(cmd,state,queries):
    data = json.dumps(dict(memory=base64.b64encode(state).decode("ascii"),queries=queries)).encode()
    proc = subprocess.run(cmd,input=data,stdout=subprocess.PIPE,check=True,timeout=60)
    result = json.loads(proc.stdout)
    if (result["bytes"]!=BYTES or len(result["choices"])!=len(queries) or result["scope"]!=["lo"] or
            result["state"]!=sha256(state).hexdigest()):
        raise ValueError("unverified decision")
    return result["choices"]


def seal(args,split,location):
    start = time.monotonic()
    keys = list(EXTRA) if split=="new" else SPEC[split]
    book = digest(location)
    cmd = decision(args.root)
    seen = {}
    table = {}
    manifest = []
    for j,key in enumerate(keys):
        for mode in (*MODALITIES,"questions"):
            name = args.home/(key+"-"+mode+".json")
            data = json.loads(name.read_bytes())
            if (data["variant"]!=mode or data["worker"]!=digest(hearing_worker.__file__) or
                    data["record"]!=digest(hearing_record.__file__) or
                    data["params"]!=digest(args.params) or data["interfaces"]!=["lo"] or
                    data["visible"] or (mode=="questions" and data["catalog"]!=book)):
                raise ValueError("incompatible observations or queries")
            table[j,mode] = data
            manifest.append(digest(name))
    for j in range(len(keys)):
        cue = table[j,"questions"]["queries"]
        for mode in MODALITIES:
            local = table[j,mode]["states"]
            other = table[(j+1)%len(keys),mode]["states"]
            for arm in ARMS:
                method = arm if arm in hearing_worker.MODES else "bound"
                queries = [[q["order"],q["cues"][method]] for q in cue]
                state = intervene(local,other,arm)
                seen[j,mode,arm] = isolated(cmd,state,queries)
            baseline = seen[j,mode,"original"]
            seen[j,mode,"question_only"] = [dict(question_only=r["question_only"]) for r in baseline]
        print(j,"closed",round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    token = sha256(json.dumps([[*k,v] for k,v in seen.items()],sort_keys=True).encode()).hexdigest()
    return seen,dict(materials=manifest,catalog=book,committed=token,books=len(keys),conditions=len(ARMS),
                     workers=len(keys)*2*len(ARMS),seconds=time.monotonic()-start)


def rows_for(seen,location,split):
    # The examiner opens the answer key only after the last decision.
    answers = json.loads(location.read_bytes())
    keys = list(EXTRA) if split=="new" else SPEC[split]
    if set(keys)!=set(answers):
        raise ValueError("wrong book group")
    labels = {}
    for j,key in enumerate(keys):
        _,labels[j] = prepare(answers[key],66371+j)
        if (len(labels[j])!=12 or sum(x["correct"] is None for x in labels[j])!=3
                or sum(x["kind"]=="order" for x in labels[j])!=3):
            raise ValueError("wrong balance")
    rows = []
    for (j,mode,arm),choices in seen.items():
        for item,response in zip(labels[j],choices,strict=True):
            rows.append(dict(book=j,mode=mode,condition=arm,variant=arm,response=response,**item))
    return rows


def summarize(rows,thresholds):
    summary = {}
    for row in rows:
        method = row["condition"]
        active = method if method in hearing_worker.MODES else "bound"
        label = grade(row,*thresholds[active])
        key = row["mode"]+"-"+method
        rec = summary.setdefault(key,dict(total=Counter(),by_book={},by_kind={},outcomes={}))
        rec["total"][label] += 1
        rec["by_book"].setdefault(row["book"],Counter())[label] += 1
        k = "missing" if row["correct"] is None else row["kind"]
        rec["by_kind"].setdefault(k,Counter())[label] += 1
        rec["outcomes"].setdefault(row["book"],{})[row["index"]] = label
    return summary


def calibrate(rows):
    settings = {}
    for name in hearing_worker.MODES:
        active = [dict(r,variant="adaptive") for r in rows if r["condition"]==name]
        cutoff,margin,_ = select(active)
        settings[name] = [cutoff,margin]
    return settings


def main(args):
    source = args.exam if args.split=="new" else BASE/("chapter_practice.json" if args.split=="development"
                                                      else "chapter_examination.json")
    if source is None or (args.split=="development")!=(args.practice is None):
        raise ValueError("fit on development only")
    manifest = dict(source=digest(__file__),actor=digest(hearing_answer.__file__),
                    encoder=digest(hearing_worker.__file__),params=digest(args.params))
    if args.practice is not None:
        previous = json.loads(args.practice.read_bytes())
        if previous["manifest"]!=manifest or previous["split"]!="development":
            raise ValueError("no matched calibration")
        settings = previous["settings"]
    seen,receipt = seal(args,args.split,source)
    rows = rows_for(seen,source,args.split)
    if args.practice is None:
        settings = calibrate(rows)
    metrics = summarize(rows,settings)
    other = {}
    for name,t in [("fixed",[0.,.05]),("forced",[-1.,0.])]:
        values = summarize(rows,{k:t for k in settings})
        other[name] = {k:v["total"] for k,v in values.items()}
    return dict(split=args.split,manifest=manifest,receipt=receipt,settings=settings,metrics=metrics,
                controls=other,practice=digest(args.practice) if args.practice else None)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("root","params","home"):
        cli.add_argument(field,type=Path)
    cli.add_argument("split",choices=("development","holdout","new"))
    cli.add_argument("--practice",type=Path)
    cli.add_argument("--exam",type=Path)
    print(json.dumps(main(cli.parse_args()),indent=2,allow_nan=False))
