"""Independent, non-dispatching replay of a sealed prefix of a private observation run.

The public result consists of counts and costs only. Source pixels, answers,
local locations, trajectories and transcribed notifications stay private.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from time import monotonic,process_time

import torch

from . import intent,m01_live,private_stream,world_fit,perceptual_stream
from .conjecture import canonical,digest


def verify_actions(history,catalog):
    starts,finished,streams,findings = {},set(),[],Counter()
    controller,workers,cpu = [],[],0.
    for event in history.events:
        if event.speaker=="private-reader/v1":
            entry = json.loads(event.content)
            data = entry["data"]
            if (event.uid!="reader-"+str(entry["id"]) or event.based_on!=tuple(entry["refs"])
                    or event.reasons or event.cuts):
                raise ValueError("unidentified or promoted self-report")
            if entry["kind"]=="activity_proposal":
                starts[event.uid] = entry
            elif entry["kind"]=="activity_receipt":
                key, = event.based_on
                if key in finished or key not in starts:
                    raise ValueError("no such pending activity")
                started = starts[key]
                if started["at"]>entry["at"] or data["activity"]!=started["data"]["activity"]:
                    raise ValueError("changed proposal")
                if data.get("content") is not None:
                    saved = json.loads((catalog/("private-"+key+".json")).read_bytes())
                    if data["activity"]=="OBSERVE":
                        expected = (saved["answer"] if data["status"]=="proposed" and
                                    data["postcheck"]=="admit" else None)
                        if data["claim"]!=expected or data["decision"] is not None:
                            raise ValueError("altered visual report")
                    elif intent.plan(saved["answer"])!=data["decision"]:
                        raise ValueError("altered decision")
                    if (digest(saved)!=data["content"]
                            or digest(saved["prompt"])!=started["data"]["question"]
                            or data["model"]!=saved["model"]):
                        raise ValueError("changed interpretation")
                finished.add(key)
                if data["decision"] is not None:
                    findings[data["decision"]["action"]] += 1
                workers.append((started["at"],entry["at"]))
                cpu += data["cost"]["controller"]
        elif event.speaker=="observer-plan/v1":
            controller.append((event.uid,event.happened/1e6,json.loads(event.content)["activity"]))
        elif event.speaker=="activity-receipt/v1":
            if (not controller or event.based_on[0]!=controller[-1][0]
                    or json.loads(event.content)["activity"]!=controller[-1][2]):
                raise ValueError("activity or attribution mismatch")
            _,begin,activity = controller.pop()
            streams.append((begin,event.happened/1e6,activity))
    # Only charge overlap once. Pending jobs censor an interval, never imply a complete rest.
    open_jobs = set(starts)-finished
    if streams:
        workers.extend((starts[k]["at"],streams[-1][1]) for k in open_jobs)
    occupied = []
    for a,b in sorted(workers):
        if occupied and occupied[-1][1]>=a:
            occupied[-1][1] = max(occupied[-1][1],b)
        else:
            occupied.append([a,b])
    quiet = overlap = 0.
    for a,b,label in streams:
        if label=="REST":
            quiet += max(0.,b-a)
            overlap += sum(max(0.,min(b,v)-max(a,u)) for u,v in occupied)
    return dict(proposed=len(starts),consumed=len(finished),pending=len(open_jobs),
                choices=dict(findings),registered_cpu_s=cpu,sensor_rest_s=quiet,
                optional_overlap_s=overlap,rest_without_registered_work_s=max(0.,quiet-overlap),
                pending_sensor=len(controller))


def audit(index,source,history,where):
    timing = []
    previous = image = None
    changed = active = covered = live = loud = seen = 0
    counters = Counter()
    causes = Counter()
    detailed = index[0].get("fine") is not None
    with ((where/"changes.jsonl").open("rb") if detailed else nullcontext()) as trace:
        stream = perceptual_stream.group(m01_live.file_rows(source,1),trace,check=True)
        for n,step in enumerate(index):
            item,seal = next(stream)
            if item["seq"]!=n or step["seq"]!=n:
                raise ValueError("unexpected source order")
            sensed = history.read("sensed-"+str(n))
            record = json.loads(sensed.content)
            interval,measured = m01_live.read_senses(item,previous)
            actual = m01_live.decode(item,image)
            motion = (m01_live.vantage.regions(m01_live.field(image),m01_live.field(actual),
                                              legacy="acquired" not in step)
                      if actual is not None and image is not None and image!=actual else None)
            if actual is not None:
                image = actual
            if (record["interval"]!=interval or record["source"]!=seal
                    or record["frame"]!=item["sha256"] or record["at"]!=item["utc"]
                    or step["utc"]!=record["at"] or step["ref"]!=sensed.uid
                    or step.get("fine")!=item.get("detail_batch")
                    or record["moved"]!=motion or step["visual"]!=motion or step["score"]!=record["forecast"]
                    or canonical(record["metrics"])!=canonical(m01_live.physiology.encoded(measured))):
                raise ValueError("unreproducible sensor summary")
            if step["live_forecast"]:
                if not record["forecast"]["live"] or n==0:
                    raise ValueError("misrepresented historical backfill")
                if index[n-1]["now"]>=perceptual_stream.measured_at(item):
                    raise ValueError("earlier forecast not yet sealed")
                live += 1
                timing.append(record["forecast"]["elapsed"])
            if step["cover"]!=interval["covered"]:
                raise ValueError("changed coverage")
            covered += step["cover"]
            changed += motion is not None
            active += bool(interval["active"])
            loud += interval["active"]
            seen += bool(item["view"])
            if detailed:
                counters.update({k:v for k,v in step["fine"]["counts"].items() if k!="gap"})
                causes.update(step["fine"]["reasons"])
            previous = item
        if detailed and previous["terminal"] and trace.read(1):
            raise ValueError("extra events after stream ended")
    return dict(messages=len(index),covered=covered,changes=changed,views=seen,live=live,
                sampled_frames=previous["frames"],samples_missed=previous["failures"],
                max_gap_s=max(json.loads(history.read(x["ref"]).content)["interval"]["gap"] for x in index),
                duration_s=previous["t"],audio_frames=previous["blocks"],acoustic_ticks=active,
                native=dict(counters),causes=dict(causes),
                above_floor_blocks=loud,ended=previous["terminal"],
                capture_cpu_s=previous["process"],completed_helpers_cpu_s=previous["reaped"])


def review(where,source,weights,count=None):
    begin,cpu = monotonic(),process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    index = intent.read_index(where)
    if count is not None:
        if not 1<=count<=len(index):
            raise ValueError("incomplete prefix")
        index = index[:count]
    expected = index[-1]["status"]
    net,meta = world_fit.load(weights)
    if meta["digest"]!=expected["state"]["revision"]:
        raise ValueError("changed backbone")
    tape = private_stream.Tape(where/"history.bin",expected["head"])
    session,proof = private_stream.playback(net,meta["digest"],tape)
    if (session.status()!=expected["state"] or proof["pairs"]!=expected["pairs"]
            or proof["replayed_effects"]):
        raise ValueError("state diverged")
    history = session.owner.history
    return dict(pairs=proof["pairs"],events=history.version,replayed_effects=proof["replayed_effects"],
                pending_wait=bool(session.status()["ticket"]),observations=audit(index,source,history,where),
                optional=verify_actions(history,where),wall=monotonic()-begin,cpu=process_time()-cpu)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("where","source","weights"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--count",type=int)
    args = cli.parse_args()
    print(canonical(review(**vars(args))))
