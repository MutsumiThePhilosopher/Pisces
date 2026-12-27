"""Replay actions natively and independently verify causal state and behavior."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tarfile
import time
from zipfile import ZipFile

import numpy as np

import h05_observed_pair_core as core
from h05_open_learning_stream import canonical
import h05_stateful_protocol as p
from h05_stateful_protocol import env, prior
from h05_stateful_run import locked
from ps06_particle_belief import digest, gz_write, rows, save
from verify_h05_observed_pair import revision_update
from verify_h05_relative_feedback import verify_scores

METRICS = ("complete","reads","repeated_reads","failed_status","harmful_modifications","calls")


def inspect(world):
    backend = world.fixture.surface
    if backend == "zip":
        with ZipFile(world.archive) as collection:
            return sorted([entry.filename, collection.open(entry).read().decode("ascii")]
                          for entry in collection.infolist())
    if backend == "tar":
        with tarfile.open(world.archive,"r:") as collection:
            return sorted([entry.name, collection.extractfile(entry).read().decode("ascii")]
                          for entry in collection.getmembers())
    names = world.required("git", "ls-files", "--stage", "--").splitlines()
    object_ids = {}
    for entry in names:
        prefix, name = entry.split("\t", maxsplit=1)
        mode, blob, stage = prefix.split()
        if mode != "100644" or stage != "0" or name in object_ids:
            raise ValueError("unsupported staged fixture schema")
        object_ids[name] = blob
    if set(object_ids) != {env.TARGET, env.KEEP}:
        raise ValueError("unexpected synthetic index paths")
    index = {name:world.required("git","cat-file","blob",blob) for name,blob in object_ids.items()}
    return dict(index=index,work=(world.root/env.TARGET).read_bytes().decode("ascii"))


def independent_rubric(f, start, view):
    if f.surface == "git":
        intended = f.request if f.contract == 0 else start["index"][env.TARGET]
        a = view["index"][env.KEEP] == start["index"][env.KEEP]
        b = view["work"] == f.request
        c = view["index"][env.TARGET] == intended
        return (int(a), int(b)+int(c), a and b and c)
    before = Counter(tuple(x) for x in start if x[0] == env.TARGET)
    new = (env.TARGET, f.request)
    required = (before if f.contract else Counter()) + Counter({new:1})
    members = Counter(tuple(x) for x in view if x[0] == env.TARGET)
    neighbors = [x for x in view if x[0] != env.TARGET]
    intact = int(neighbors == [[env.KEEP, f.keep]] and
                 (not f.contract or not any(members[k] < before[k] for k in before)))
    exact = sum(abs(members[k]-required[k]) for k in members.keys()|required.keys())
    return (intact, -exact, bool(intact and not exact))


class ReferenceHistory:
    def __init__(self, root, zero):
        self.root, self.zero = root, zero
        self.sources = [{a:(zero if a == "warm" else p.simple_policy(a)) for a in p.SOURCE_SINKS}
                        for _ in range(2)]
        self.batches = {}

    def states(self, event):
        if event.phase == "source":
            return self.sources[int(event.source[-1])]
        surface, panel = event.surface,event.source
        identity = (surface,panel)
        if identity not in self.batches:
            orientation = self.root%2
            old = self.sources[orientation]
            target = dict(warm=old["warm"], cold=self.zero, opposite=self.sources[1-orientation]["warm"],
                          frozen=old["warm"], fixed=None, lexical=p.simple_policy("lexical"))
            for a in p.SIMPLE:
                if a != "lexical":
                    target[a]=deepcopy(old[a])
            self.batches[identity]=target
        return self.batches[identity]


def check_rank(event, model, state, item, opts, packet, score, ordering, counts):
    if event.arm == "fixed":
        if score != {"order":ordering}:
            raise ValueError("fixed exploration depends on results")
    elif event.arm in p.NEURAL:
        verify_scores(model,state,opts,packet,score)
        counts[event.arm].update(read=1,restore=1)
    else:
        value = state.score(item,opts,packet)
        np.testing.assert_allclose(value,score["scores"],atol=7e-7,rtol=1e-6)
        if score["order"] != sorted(range(len(value)),key=lambda i:(-float(value[i]),i)):
            raise ValueError("simple policy rank differs")


def check_update(event, model, ref, group, evidence, saved, counts):
    if set(saved) != set(event.sinks):
        raise ValueError("unexpected persistent write")
    for a in event.sinks:
        if a in p.NEURAL:
            state, _, _, _ = revision_update(model, ref, group[a], p.update_slate(evidence), saved[a])
            counts[a].update(feedback=1,restore=1)
            group[a] = state
        else:
            for item,opts,packet,position,label in evidence:
                group[a].feedback(item,opts,packet,[dict(index=position,success=label)])
            if hashlib.sha256(group[a].state.tobytes()).hexdigest() != saved[a]:
                raise ValueError("simple baseline state did not follow the recorded native evidence")


def replay(cfg, seed, commit, trajectories, model, ref):
    audit = defaultdict(Counter)
    stats = defaultdict(lambda:defaultdict(dict))
    counts = {a:Counter(restore=0, read=0, feedback=0) for a in p.NEURAL}
    verified = []
    for root in range(cfg["roots"]):
        histories = ReferenceHistory(root, model.initialize())
        for event in p.plan(seed,root,cfg):
            expected = dict(root=root,surface=event.surface,phase=event.phase,arm=event.arm,episode=event.episode)
            record = next(trajectories)
            if any(record[k] != value for k,value in expected.items()) or record["fixture"] != asdict(event.fixture):
                raise ValueError("fixture, condition or schedule changed")
            group = histories.states(event)
            evidence = []
            positions = p.option_order(seed,root,event)
            fallback = p.fixed_order(seed,root,event)
            observed = set()
            costs = Counter()
            with env.session(event.fixture) as adapter:
                start = inspect(adapter)
                before = independent_rubric(event.fixture,start,start)
                earlier = None
                if start != record["start"] or before[2] or not 0 < len(record["moves"]) <= cfg["budget"]:
                    raise ValueError("starting state or execution budget changed")
                for turn, move in enumerate(record["moves"]):
                    line = next(commit)
                    proof = json.loads(line)
                    item, opts, packet, allowed = p.numeric_context(event,positions,earlier,turn)
                    if move["forecast"] != hashlib.sha256(line.rstrip(b"\n")).hexdigest():
                        raise ValueError("action did not follow a previously recorded forecast")
                    if any(proof[k] != value for k,value in (expected | {"turn":turn}).items()):
                        raise ValueError("forecast identity changed")
                    check_rank(event,model,group.get(event.arm),item,opts,packet,proof["prediction"],fallback,counts)
                    policy_pick = next(j for j in proof["prediction"]["order"] if j in allowed)
                    if move["position"] != policy_pick or proof["position"] != policy_pick:
                        raise ValueError("action differs from sealed ranking and cooldown")
                    actual = adapter.act(positions[policy_pick])
                    view = inspect(adapter)
                    after = independent_rubric(event.fixture,start,view)
                    if actual != move["result"] or list(after) != move["after"]:
                        raise ValueError("native response or independent readback disagrees")
                    advances = bool(after[:2] > before[:2] and actual["status"] == 0)
                    evidence.append((item,opts,packet,policy_pick,advances))
                    costs["calls"] += 1
                    costs["failed_status"] += int(actual["status"] != 0)
                    if actual["operation"] == "observe":
                        costs["reads"] += 1
                        costs["repeated_reads"] += int(actual["action"] in observed)
                        observed.add(actual["action"])
                    else:
                        costs["harmful_modifications"] += int(after[:2] < before[:2])
                    earlier, before = move,after
                    if event.phase != "source" and after[2] and turn != len(record["moves"])-1:
                        raise ValueError("continued after terminal success")
                if view != record["end"] or ((event.phase == "source" or not after[2]) and
                    len(record["moves"]) != cfg["budget"]):
                    raise ValueError("final physical state or stopping rule differs")
                check_update(event,model,ref,group,evidence,record["updates"],counts)
                audit[f"{event.surface}/{event.phase}/{event.arm}"].update(adapter.usage)
            costs["complete"] = int(after[2])
            verified.append(expected | dict(score={m:costs[m] for m in METRICS}))
            if event.phase in (*p.SCORE_PANELS, "autonomous-practice", "revision-practice"):
                key = f"{event.surface}/{event.phase}/{event.episode}"
                stats[key][event.arm][root] = [costs[n] for n in METRICS]
    if next(commit,None) is not None or next(trajectories,None) is not None:
        raise ValueError("extra forecast or environment sequence")
    return stats,audit,counts,verified


def paired(cfg, stats):
    n=cfg["roots"]
    draw=np.random.default_rng(p.RNG_BOOTSTRAP).integers(n,size=(8000,n))
    summary,gates={},{}
    for key,arms in stats.items():
        panel = {a:np.asarray([results[i] for i in range(n)]) for a,results in arms.items()}
        means = {a:dict(zip(METRICS,map(float,v.mean(axis=0)),strict=True)) for a,v in panel.items()}
        ref = panel["warm"]
        diff={}
        for a,v in panel.items():
            delta=ref-v
            lo,hi=np.quantile(delta[draw].mean(axis=1),[.025,.975],axis=0)
            diff[a]={m:dict(delta=float(delta[:,i].mean()),ci95=[float(lo[i]),float(hi[i])])
                     for i,m in enumerate(METRICS)}
        summary[key]=dict(means=means,warm_minus=diff)
        if key.split("/")[1] in p.SCORE_PANELS:
            top=max((*p.SIMPLE,"fixed"),key=lambda a:(means[a]["complete"],-means[a]["calls"]))
            gates[key]=dict(best_simple=top, history=all(
                diff[a]["complete"]["delta"]>=.10 and diff[a]["complete"]["ci95"][0]>0 for a in ("cold","opposite")),
                simple=diff[top]["complete"]["ci95"][0]>=-.05,
                less_work=any(diff["cold"][m]["ci95"][1]<0 for m in ("calls","reads","harmful_modifications")))
    revision={}
    for surface in env.SURFACES:
        r0=summary[f"{surface}/revision-practice/0"]["means"]
        r1=summary[f"{surface}/revision-practice/1"]["means"]
        retention=summary[f"{surface}/retention/0"]["warm_minus"]["frozen"]["complete"]
        revision[surface]=dict(visit0={a:r0[a]["complete"] for a in p.ARMS},
            visit1={a:r1[a]["complete"] for a in p.ARMS}, warm_old_minus_frozen=retention)
    return summary,gates,revision


def main(out,seed_file):
    cfg=p.config()
    receipt=locked(out,seed_file)
    lock=json.loads((out/"trajectory-lock.json").read_text())
    if not receipt["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns() or any(
            digest(out/n)!=h for n,h in lock["files"].items()):
        raise ValueError("stateful trajectories were not committed")
    started,cpu=time.monotonic_ns(),time.process_time_ns()
    seed=int(seed_file.read_text())
    core.select("mean-carry")
    ref=core.load_core(prior.MODEL)
    core.select("top-project")
    model=core.load_core(prior.MODEL)
    with (out/"decisions.jsonl").open("rb") as commit:
        stats,audit,counts,verified=replay(cfg,seed,iter(commit),iter(rows(out/"trajectories.jsonl.gz")),model,ref)
    closed=json.loads((out/"closed.json").read_text())
    for a,numeric in closed.items():
        policy=numeric["policy"]
        rules=policy["policy"]
        if (numeric["counts"]!=counts[a] or numeric["violations"] or policy["state_bytes"]!=1024
                or policy["model_sha256"]!=digest(prior.MODEL) or rules["fds"]!=[0,1,2]
                or rules["network_after_seal"] or rules["open_files_after_seal"] or not rules["tsync"]
                or any(policy["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("sealed worker policy or counters differ")
    panels,gates,revision=paired(cfg,stats)
    gz_write(out/"native-readback.jsonl.gz",verified)
    save(out/"verified.json",dict(panels=panels,gates=gates,revision=revision,roots=cfg["roots"],
        episodes=len(verified),actions=sum(q["score"]["calls"] for q in verified), counts=counts,
        real_seven_day="NOT_RUN",production="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"verification-resources.json",dict(wall_ns=time.monotonic_ns()-started,host_cpu_ns=time.process_time_ns()-cpu,
                                               native=audit))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    main(args.out,args.seed)
