"""Audit stored, independent outputs. No training or generation in this process."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from . import event_grade,explicit_grade,seal
from .backbone import file_id
from .encounters import ROLES
from .event_score import frequency,score


def comparisons(ledger):
    n = ledger["pairs"]
    plan,_,_ = seal.materialize(ledger["suite"],ledger["seed"],n)
    y = np.array([[case.evidence(q)[1].day for q in questions] for case,questions in plan])
    changed = y[::2]!=y[1::2]
    if not np.all(changed.sum(1)==1):
        raise ValueError("intervention must be unique")
    roles = changed.argmax(1)%3
    if not np.array_equal(roles,np.arange(n)%3):
        raise ValueError("wrong question allocation")
    return plan,y,changed,roles


def by_role(v,roles):
    if len(v)!=len(roles):
        raise ValueError("role alignment")
    return {name:frequency(v[roles==i]) for i,name in enumerate(ROLES)}


def diagnostics(plan,y,changed,roles,data,key,record):
    outcome,extra = event_grade.arm(data,key)
    trial = score(plan,outcome,native=extra)
    if trial!=record:
        raise ValueError("scoring results changed")
    word,pages,actions,_ = outcome.numpy()
    if extra is None:
        ix,confidence = word.argmax(2),word.max(2)
    else:
        ix,confidence,_ = (t.numpy() for t in extra)
    matches = ix==y
    language = (matches[::2]&matches[1::2])[changed]
    joint = np.array(trial["pair_joint"],dtype=bool)
    if (language.sum()!=trial["intervened_both"]["answer"]["success"] or
            joint.sum()!=trial["intervened_both"]["joint"]["success"] or (joint&~language).any()):
        raise ValueError("paired diagnostics inconsistent")
    incorrect = ~matches
    warned = confidence>.9
    changed_word = ix[::2]!=ix[1::2]
    if extra is not None:
        actual = data[("native" if key=="no_feedback" else key)+".actual_id"].numpy()
        changed_word = actual[::2]!=actual[1::2]
    changed_page = np.any((pages[::2]>.5)!=(pages[1::2]>.5),axis=-1)
    changed_action = actions[::2]!=actions[1::2]
    collateral = (changed_word|changed_action|changed_page)[~changed]
    grouped = dict(language=by_role(language,roles),joint=by_role(joint,roles))
    # For unrestricted answers two different out-of-task tokens both have
    # the coarse code -1. Count distinct actual token IDs here as well.
    detail = dict(roles=grouped,language=frequency(language),joint=frequency(joint),
                  actual_changes_unrelated=frequency(collateral),
                  coarse_changes_unrelated=trial["changed_unrelated"],
                  word_changes_unrelated=frequency(changed_word[~changed]),
                  wrong_if_over_90=frequency(incorrect[warned]),high_among_wrong=frequency(warned[incorrect]),
                  predicted_unknown_if_unknown=frequency(ix[y==7]==7),
                  predicted_unknown_if_known=frequency(ix[y!=7]==7),
                  deferral_if_unknown=trial["deferral_when_unknown"],deferral_if_known=trial["unneeded_deferral"],
                  outputs_outside=trial["outside_vocabulary"],single=trial["single"],
                  confirmed_versions=trial["two_versions_after_change"],source_errors=trial["source_confusions"],
                  brier=trial["forecast_brier"],all_twelve=trial["paired_all_twelve"])
    return detail,language.astype(int),joint.astype(int)


def stored(stem,ledger,analysis):
    path = Path(str(stem)+"-trial.json")
    answers = Path(str(stem)+"-answers.safetensors")
    trial = json.loads(path.read_text())
    r,w = trial["responder"],trial["encoder"]
    if (trial["protocol"]!=ledger or file_id(answers)!=r["outputs"] or r["memory"]!=w["memory"]
            or w["arrivals"]!=ledger["digests"]["arrivals"] or r["questions"]!=ledger["digests"]["later"]
            or r["basis"]!=w["basis"] or r["base"]["revision"]!=w["base"]["revision"]):
        raise ValueError("incompatible experiment")
    data = event_grade.unshuffle(load_file(str(answers)),ledger["seed"],ledger["pairs"])
    if "tokens" in r:
        event_grade.confirm_outputs(data,r["tokens"])
    conditions,language,joint = {},{},{}
    for key in ("base","no_time","no_similarity","zero","native","no_feedback","cut_read","clear"):
        if key in trial["scores"]:
            row,l,j = diagnostics(*analysis,data,key,trial["scores"][key])
            conditions[key],language[key],joint[key] = row,l,j
    cost = dict(encoder_s=w["ticks"][-1]["seconds"],responder_s=r["elapsed"],history_bytes=w["bytes_per_history"],
                writer_rss_kib=w["resources"]["max_process_rss_kib"],reader_rss_kib=r["resources"]["max_process_rss_kib"],
                requests=r["requests"])
    return dict(digest=file_id(path),model=r["base"]["revision"],conditions=conditions,cost=cost),language,joint


def run(args):
    protocol = args.folder/"evaluation.json"
    ledger = json.loads(protocol.read_text())
    if ledger["generator"]!=file_id(seal.__file__):
        raise ValueError("wrong generator")
    plan = comparisons(ledger)
    report,words,joints = {},{},{}
    for name in args.stems:
        if name.name in report:
            raise ValueError("duplicate arm")
        summary,w,j = stored(name,ledger,plan)
        report[name.name],words[name.name],joints[name.name] = summary,w,j
    raw = {}
    external = {}
    if args.explicit:
        manifest = json.loads(Path(str(args.explicit)+".json").read_text())
        external = explicit_grade.grade(ledger,args.folder/"prompts.json",manifest,
                                        Path(str(args.explicit)+".safetensors"))
        raw = {name:d["pair_ok"] for name,d in external["summary"].items()}
    contrasts = {}
    for name in report:
        changes = {}
        if "native" in words[name]:
            for k in ("cut_read","no_feedback","base"):
                changes["joint_minus_"+k] = event_grade.paired_changes(joints[name]["native"],joints[name][k])
        for k in ("native","base"):
            if k not in words[name]:
                continue
            for ref,values in raw.items():
                changes[k+"_speech_minus_"+ref] = event_grade.paired_changes(words[name][k],values)
        contrasts[name] = changes
    between = {}
    anchor = args.stems[0].name
    for key in list(joints)[1:]:
        mode = "native" if "native" in joints[key] and "native" in joints[anchor] else "base"
        between[key] = dict(against=anchor,mode=mode,
                            language=event_grade.paired_changes(words[key][mode],words[anchor][mode]),
                            joint=event_grade.paired_changes(joints[key][mode],joints[anchor][mode]))
    return dict(program=file_id(__file__),protocol=ledger,results=report,external=external,contrasts=contrasts,
                differences=between,unit="One paired background. Same names recur. Do not pool seeds.",
                boundary="Speech and joint outcomes are separate. The explicit path has no action. Compute differs.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("stems",type=Path,nargs="+")
    cli.add_argument("--explicit",type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
