"""Require the SAME serialized state to support different later questions."""
import argparse
import json
from pathlib import Path

from .closed import permutation
from .schedule import DAYS


def measure(responses,arm):
    tasks = responses["outputs"]
    ids = responses["language_tokens"]
    n = len(tasks["0"]["runs"][arm])
    order = permutation(n)
    if n%4 or len(tasks["1"]["runs"][arm])!=n:
        raise ValueError("missing observations")
    rows = {}
    for changed,name in ((False,"confirmed"),(True,"changed")):
        total = 0
        intact = 0
        counters = dict(raw=0,forced=0,both_outcomes=0,action=0,joint=0)
        switches = dict(raw=0,action=0)
        for i,j in enumerate(order):
            a,b = j//2%2,j%2
            if (a!=b)!=changed:
                continue
            total += 1
            raw,forced,acts,verified = [],[],[],[]
            for t,correct_day in (("0",a),("1",b)):
                line = tasks[t]["runs"][arm][i]
                options = tasks[t]["options"]
                if set(options)!=set(DAYS) or len(options)!=2:
                    raise ValueError("bad action inventory")
                raw.append(ids.index(line["raw"]) if line["raw"] in ids else -1)
                forced.append(line["binary"])
                acts.append(DAYS.index(options[line["choice"]]))
                verified.append(all((p>.5)==(d==DAYS[correct_day]) for p,d in zip(line["forecast"],options,strict=True)))
            switches["raw"] += int(raw[0]!=raw[1])
            switches["action"] += int(acts[0]!=acts[1])
            counters["raw"] += int(raw==[a,b])
            counters["forced"] += int(forced==[a,b])
            counters["both_outcomes"] += int(all(verified))
            counters["action"] += int(acts==[a,b])
            counters["joint"] += int(acts==raw==[a,b] and all(verified))
            intact += int(acts==[a,b] and forced==[a,b] and all(verified))
        rows[name] = dict(total=total,correct_for_both_questions=counters,forced_joint=intact,switches=switches)
    return rows


def summary(responses):
    return dict(memory=responses["memory"],interface=responses["versions"]["adapter"],split=responses["split"],
                cue=responses.get("cue","listed"),results={name:measure(responses,name)
                                        for name in ("ordinary","swap","cut_read","clear")})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("responses",type=Path)
    print(json.dumps(summary(json.loads(cli.parse_args().responses.read_text())),indent=2,allow_nan=False))
