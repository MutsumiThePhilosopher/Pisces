"""Read back exact native I/O, reconstruct the learned state, and score arm effects."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

import h05_open_learning_cli as experiment
from h05_open_learning_core import FEATURES,HIDDEN,STATE_BYTES,SLOTS,WIDTH,load_core
from ps06_particle_belief import digest, rows, save

# Scorer-only semantic witnesses. These are never imported by the learner.
ORACLE = dict(zip(experiment.WORDING,(
    "--reverse","--numeric-sort","--ignore-case","--unique","--repeated","--unique","--ignore-case",
    "--count","--ignore-case","--invert-match","--line-regexp","--count","--lines","--words","--bytes","--max-line-length",
),strict=True))
SIGN = ["first","within_budget","failed_attempts","invocations"]


def verify_receipt(item,flag,scratch,old=None):
    app, atoms = item["app"],item["atoms"]
    args = [str(experiment.program(app))]
    if flag:
        args.append(flag)
    args += ["--"]+atoms
    if atoms:
        args.append("-")
    p = subprocess.run(args,input=item["stdin"].encode(),capture_output=True,cwd=scratch,
                       env=experiment.ENV | {"TMPDIR":str(scratch)},timeout=3)
    output = dict(status=p.returncode,stdout=p.stdout.decode("ascii",errors="backslashreplace"),
                  stderr=p.stderr.decode("ascii",errors="backslashreplace"))
    if old is not None and old != output:
        raise ValueError("recorded program output did not read back")
    return output


def forward(vector, model):
    return np.tanh(vector @ model.projection+model.bias).astype(np.float32)/np.float32(np.sqrt(HIDDEN))


def readback(weights, variance, hidden, offset, label):
    activation = np.dot(hidden,weights)+offset
    posterior = 1/(1+np.exp(-min(12,max(-12,activation))))
    candidate_variance = variance*.97+np.square(hidden)
    updated = weights*.996 + (.43 * (label-posterior)) * hidden / np.sqrt(candidate_variance+.08)
    return np.clip(updated,-2,2).astype(np.float32),candidate_variance.astype(np.float32)


def check_state(observed,weights,variance):
    for name,numeric in (("fast",weights),("trace",variance)):
        np.testing.assert_allclose(observed[name],numeric,atol=4.e-7,rtol=1.e-6)


def compile_practice(cfg,catalog,model,world,scratch):
    rebuilt = {}
    controls = experiment.Controls()
    for mode in ("history","exchange","autonomous"):
        weights = np.zeros(HIDDEN,np.float32)
        variance = weights.copy()
        ordered = world[mode]
        if len(ordered) != len(cfg["training_tasks"])*cfg["rounds"]:
            raise ValueError("practice action budget differs")
        donor = world["world"]+(cfg["worlds"] if mode=="exchange" else 0)
        for i, ident in enumerate(cfg["training_tasks"]):
            item = experiment.task(ident,[cfg["rng_seed"],donor,i,5],False)
            choices,packet = experiment.positions(item,catalog)
            historical = ordered[i*cfg["rounds"]:(i+1)*cfg["rounds"]]
            used = set()
            for j,row in enumerate(historical):
                index = row["index"]
                if row["item"] != item or row["trial"] != j or index in used or choices[index][0] != row["flag"]:
                    raise ValueError("practice candidate or public task changed")
                if mode == "autonomous":
                    scores = forward(packet[:len(choices),:FEATURES],model)@weights+packet[:len(choices),-2]
                    for taken in used:
                        scores[taken] = -32.
                    if int(scores.argmax()) != index:
                        raise ValueError("autonomous practice action was not model-selected")
                else:
                    rng = np.random.default_rng([cfg["rng_seed"],donor,i,991])
                    first = int(packet[:len(choices),-2].argmax())
                    queue = [first,*rng.choice(sorted(set(range(len(choices)))-{first}),size=cfg["rounds"]-1,replace=False)]
                    if int(queue[j]) != index:
                        raise ValueError("yoked practice changed")
                used.add(index)
                native = verify_receipt(item,row["flag"],scratch,row["receipt"])
                label = native["status"]==0 and native["stdout"]==experiment.expected(item)
                if label != row["success"]:
                    raise ValueError("feedback did not match native result")
                hidden = forward(packet[index,:FEATURES],model)
                weights,variance = readback(weights,variance,hidden,packet[index,-2],label)
                if mode == "history":
                    controls.feedback(item,choices[index],packet[index],label)
            if i==2 and mode=="history":
                check_state(world["states"]["frozen"],weights,variance)
                rebuilt["frozen"] = weights.copy()
        check_state(world["states"][mode],weights,variance)
        rebuilt[mode] = weights
    rebuilt["zero"] = np.zeros(HIDDEN,np.float32)
    check_state(world["states"]["zero"],rebuilt["zero"],rebuilt["zero"])
    return rebuilt,controls


def scores(cfg,values):
    n=len(values)
    rng = np.random.default_rng(cfg["rng_seed"]+55)
    draw = rng.integers(n,size=(cfg["bootstrap_draws"],n))
    arms = (*cfg["controls"],"autonomous")
    names = ("first","within_budget","failed_attempts","invocations")
    panel = {}
    for a,arm in enumerate(arms):
        mu = values[:,a].mean(axis=0)
        delta = values[:,0]-values[:,a]
        delta[:,2:] *= -1
        bound = np.quantile(delta[draw].mean(axis=1), [.025,.975],axis=0)
        panel[arm] = {name:dict(mean=float(mu[i]),history_gain=float(delta[:,i].mean()),
                                ci95=bound[:,i].tolist()) for i,name in enumerate(names)}
    return panel


def count_io(moves, item, counter):
    for move in moves:
        counter["calls"] += 1
        counter["stdin_bytes"] += len(item["stdin"].encode())
        counter["switch_bytes"] += len(move["flag"].encode())
        counter["argument_bytes"] += sum(len(value.encode()) for value in item["atoms"])
        counter["partial_stdout_bytes"] += len(move["receipt"]["stdout"].encode())
        counter["stderr_bytes"] += len(move["receipt"]["stderr"].encode())
        counter["feedback_bytes"] += 1


def verify(out):
    started = time.monotonic()
    cfg,catalog,freeze = experiment.locked(out)
    proof = json.loads((out/"evaluation-lock.json").read_text())
    if not freeze["locked_ns"] < proof["started_ns"] < proof["closed_ns"] or any(
            digest(out/name) != h for name,h in proof["files"].items()):
        raise ValueError("pilot evidence outside the freeze")
    model = load_core(out/"slow.npz")
    arms = (*cfg["controls"],"autonomous")
    recon, samples, io = {},defaultdict(list),defaultdict(lambda:defaultdict(int))
    world_data = {}
    first_forecasts = {}
    native_count = oracle_count = 0
    seen = set()
    with tempfile.TemporaryDirectory(prefix="h05-verify-") as folder:
        scratch = Path(folder)
        current = experiment.catalogue(cfg,scratch)
        if current != catalog:
            raise ValueError("native help readback differs")
        for world in rows(out/"practice.jsonl.gz"):
            w = world["world"]
            if w in recon:
                raise ValueError("duplicated practice world")
            recon[w] = compile_practice(cfg,catalog,model,world,scratch)
            world_data[w] = world
            for arm in ("history","exchange","autonomous"):
                visited = world[arm]
                native_count += len(visited)
                for move in visited:
                    count_io([move],move["item"],io["practice/"+arm])
                    if move["trial"]==0:
                        io["practice/"+arm]["public_help_bytes"] += len(catalog[move["item"]["app"]]["receipt"]["stdout"].encode())
        if set(recon) != set(range(cfg["worlds"])):
            raise ValueError("practice world count changed")
        witnessed_oracles = {}
        for record in rows(out/"evaluation.jsonl.gz"):
            w,panel,arm,item = (record[x] for x in ("world","panel","arm","item"))
            ident = item["task"]
            key = (w,panel,ident,arm)
            if key in seen or arm not in arms or ident not in cfg["panels"][panel]:
                raise ValueError("held-out task or arm identity changed")
            seen.add(key)
            slot = cfg["panels"][panel].index(ident)
            expected_item = experiment.task(ident,[cfg["rng_seed"],w,slot,experiment.token_hash(panel)%2**32,227],True)
            if expected_item != item:
                raise ValueError("test question or unseen fixture changed")
            if key[:3] not in witnessed_oracles:
                oracle = verify_receipt(item,ORACLE[ident],scratch)
                if oracle["status"] or oracle["stdout"] != experiment.expected(item):
                    raise ValueError(f"native goal semantics disagree for {ident}")
                witnessed_oracles[key[:3]] = oracle["stdout"]
                oracle_count += 1
            choices,packet = experiment.positions(item,catalog)
            state,baselines = recon[w]
            count = 0
            moves = record["moves"]
            for j, move in enumerate(moves):
                if j>=cfg["test_budget"] or count:
                    raise ValueError("attempted after success or budget")
                if arm in state:
                    logits = forward(packet[:len(choices),:FEATURES],model)@state[arm]+packet[:len(choices),-2]
                    logits = np.where(packet[:len(choices),-1],logits,-32)
                else:
                    logits = baselines.score(arm,item,choices,packet)
                    logits[packet[:len(choices),-1]==0] = -32
                np.testing.assert_allclose(logits,move["scores"],rtol=1.e-6,atol=5.e-7)
                index = move["index"]
                if index != int(logits.argmax()) or choices[index][0]!=move["flag"] or not packet[index,-1]:
                    raise ValueError("native action inconsistent with frozen readout")
                native = verify_receipt(item,move["flag"],scratch,move["receipt"])
                success = native["status"]==0 and native["stdout"]==witnessed_oracles[key[:3]]
                if move["success"] != success:
                    raise ValueError("native test success drift")
                packet[index,-1] = 0
                count += success
                native_count += 1
            if len(moves) not in range(1,cfg["test_budget"]+1) or (not count and len(moves)!=cfg["test_budget"]):
                raise ValueError("incomplete action budget")
            if w==slot==0 and arm=="history":
                first_forecasts[panel] = moves[0]["scores"]
            samples[w,panel,arm].append([moves[0]["success"],count,len(moves)-count,len(moves)])
            count_io(moves,item,io[panel+"/"+arm])
            io[panel+"/"+arm]["public_help_bytes"] += len(catalog[item["app"]]["receipt"]["stdout"].encode())
    expected_roster = {(w,p,t,a) for w in recon for p,ts in cfg["panels"].items() for t in ts for a in arms}
    if seen != expected_roster:
        raise ValueError("incomplete native test panel")
    sealed, active = set(),0
    for witness in rows(out/"sealed.jsonl.gz"):
        panel,t = witness["panel"],witness["trace"]
        if panel in sealed:
            raise ValueError("duplicated sealed witness")
        z,r = t["sealed"],t["result"]
        if (witness["world"] or t["mode"]!="N-closed" or not t["query_after_seal"] or not r["persistent_unchanged"]
                or z["state_bytes"]!=STATE_BYTES or z["policy"]["network_after_seal"]
                or z["policy"]["open_files_after_seal"] or z["policy"]["fds"]!=[0,1,2]
                or r["think_calls"] or t["core_sha256"] != digest(experiment.CORE)
                or t["model_sha256"] != digest(out/"slow.npz")):
            raise ValueError("sealed numeric packet or policy changed")
        np.testing.assert_array_equal(r["logits"][:len(first_forecasts[panel])],first_forecasts[panel])
        sealed.add(panel)
        active = max(active,r["active_upper_bytes"])
    if sealed != cfg["panels"].keys():
        raise ValueError("incomplete sealed witness panel")
    panels={}
    for panel in cfg["panels"]:
        values = np.asarray([[np.mean(samples[w,panel,a],axis=0) for a in arms] for w in sorted(recon)])
        panels[panel] = scores(cfg,values)
    practice = {arm:sum(x["success"] for w in world_data.values() for x in w[arm]) for arm in ("history","exchange","autonomous")}
    save(out/"verified.json",dict(panels=panels,worlds=len(recon),episodes=len(seen),practice_success=practice,
         native_replay=native_count,oracle_replay=oracle_count,hardware="CPU",sealed_witnesses=len(sealed),
         logical_active_upper_bytes=active,query_bytes=WIDTH*4,output_bytes=SLOTS*4,
         history_bytes=STATE_BYTES,contrast_control_bytes=dict(literal=1024,recent=1024,linear=FEATURES*4,lexical=0),
         frozen_bytes=model.projection.nbytes+model.bias.nbytes,io=io,
         cross_surface="NOT_RUN",revision="NOT_RUN",fully_sealed_stream="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"verify-resources.json",dict(wall_s=time.monotonic()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    verify(parser.parse_args().out)
