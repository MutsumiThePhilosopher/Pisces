"""Read-only AV01 latency and coverage report, without texts or images.

Sensor and controller run on separate wall clocks. Preserve signed differences
and clock inconsistencies. Action latency ends at issue, never at a guessed
change in the scene. A completed decode does not imply understanding.
"""
from collections import Counter,defaultdict
from contextlib import closing
import argparse
import json
import math
from pathlib import Path
import sqlite3

from . import activities as a,sensory
from .perceptual_stream import measured_at
from .trajectory import materialize


def distribution(values):
    """Nearest-rank percentiles, in seconds. Negative samples are not clipped."""
    batch = sorted(values)
    n = len(batch)
    def rank(q):
        return round(batch[math.ceil(q*n)-1],4)
    return dict(n=n,p50=rank(.5),p95=rank(.95),max=rank(1.),
                negative=sum(x<0 for x in batch)) if n else dict(n=0)


def intervals(pairs):
    """Union measured intervals, including overlaps between capture workers."""
    total = overlap = 0.
    last = None
    breaks = []
    for left,right in sorted(pairs):
        if right<left:
            raise ValueError("reversed coverage bounds")
        if last is not None:
            if left>last+.001:
                breaks.append(left-last)
            if left<last:
                overlap += min(right,last)-left
        total += right-left
        last = max(last,right) if last is not None else right
    return dict(unique_s=round(total-overlap,4),overlap_s=round(overlap,4),
                gaps=distribution(breaks),total_gap_s=round(sum(breaks),4))


def timing(db,after=0):
    elapsed = defaultdict(list)
    counts = Counter()
    streams,audio_segments = {},{}
    frequencies = defaultdict(Counter)
    heard = []
    captured = {}
    starts = {}
    current = {}
    marks = {}
    def record(stage,start,end):
        if start is not None and end is not None:
            elapsed[stage].append(end-start)
    def time_of(uid):
        return captured.get(uid,captured.get(uid.removeprefix("situation:")))
    stop = db.execute("SELECT max(seq) FROM audit").fetchone()[0] or 0
    for seq,kind,value in db.execute("""SELECT seq,kind,body FROM audit WHERE seq>? AND seq<=?
            AND kind in ('sensory','percept','neural') ORDER BY seq""",(after,stop)):
        row = json.loads(value)
        if kind=="sensory":
            if row["recorded"]:
                continue
            packet = sensory.packet_at(db,row["blob"])
            now = measured_at(packet)
            captured[row["uid"]] = now
            if row.get("received"):
                record("camera.received",now,row["received"]/1.e6)
            if row.get("relay_at"):
                record("camera.relay",now,row["relay_at"]/1.e6)
                record("camera.buffer",row["relay_at"]/1.e6,row["received"]/1.e6)
            counts["camera_packets"] += 1
            counts["monitor_packets"] += int(packet["monitor"])
            counts["panoramas"] += int(bool(packet.get("canvas")))
            monitor = streams.get(row["stream"])
            if monitor is None:
                streams[row["stream"]] = dict(start=now,end=now,last=packet["seq"])
            else:
                counts["packet_numbers_missing"] += packet["seq"]-monitor["last"]-1
                monitor.update(end=now,last=packet["seq"])
            checks = packet.get("camera",{}).get("checks",[])
            counts["frame_checks"] += len(checks)
            if checks:
                counts["packets_over_2_periods"] += int(packet["gap"]>2*packet.get("period",.1))
                elapsed["camera.max_check_gap_per_packet"].append(float(packet["gap"]))
        elif kind=="percept":
            step = row["stage"]
            seen = row["captured"]
            counts[step] += 1
            if step=="audio":
                e = json.loads(materialize(db,row["packet"]))["data"]
                # Sample numbers prove continuity within a channel. A
                # sub-frame change in the wall-clock estimate is not a loss.
                channel = row["stream"],e["channel"]
                previous = audio_segments.get(channel)
                if previous is not None and not e["gap"] and previous[0]==e["start"]:
                    index = previous[1]
                    heard[index][1] = e["captured"]
                else:
                    index = len(heard)
                    heard.append([e["capture_start"],e["captured"]])
                audio_segments[channel] = e["end"],index
                counts["audio_reported_breaks"] += int(e["gap"])
                counts["late_audio_blocks"] += e.get("late_blocks",0)
                counts["audio_blocks"] += e.get("blocks",0)
            if seen is not None:
                captured[row["uid"]] = seen
                record(step+".computed",seen,row["computed"])
                record(step+".received",seen,row["at"]/1.e6)
        elif row["operation"]=="intake" and row.get("exhibit",{}).get("source") in (
                a.LANGUAGE,a.REPORT,a.CONTROL):
            _,entry = json.loads(materialize(db,row["payload"]))
            obj = json.loads(entry["content"])
            code = obj.get("kind")
            if entry["speaker"]==a.REPORT:
                reply = obj["result"]
                if obj.get("picture") and reply.get("current_at_capture"):
                    captured[entry["uid"]] = reply["observed"]
                if obj["tool"] in ("look","mouse","keys"):
                    kind = obj["tool"]+"."+obj["status"]
                    counts[kind] += 1
                    if obj.get("actual_start"):
                        record(kind+".return",obj["actual_start"]/1.e6,obj["arrived"]/1.e6)
                    if obj["status"]=="confirmed" and obj["effect"] in marks:
                        record(kind+".observation_to_receipt",marks[obj["effect"]],obj["arrived"]/1.e6)
            elif code=="issued" and obj["tool"] in ("look","mouse","keys"):
                issued = obj["issued"]/1.e6
                record(obj["tool"]+".dispatch",obj["prepared"]/1.e6,issued)
                if obj.get("anchor"):
                    anchor = obj["anchor"][0] if obj["tool"]=="keys" else obj["anchor"]
                    at = time_of(anchor["ref"])
                    if at is None:
                        counts["anchor_outside_window"] += 1
                    else:
                        marks[obj["id"]] = at
                        record(obj["tool"]+".observation_to_issue",at,issued)
            elif code=="working":
                working = json.loads(materialize(db,obj["request"]))
                snap = working["context"]
                # Count each observed screen once per presentation, even
                # when its panorama and three crops are simultaneously shown.
                refs = {snap["refs"][k["ref"]] for k in snap.get("shown",())}
                if not refs:
                    counts["work_without_explicit_raster_bindings"] += 1
                channels = {}
                for ref in refs:
                    at = time_of(ref)
                    if at is not None:
                        historical = ref==(snap.get("overlap") or {}).get("old")
                        channels[ref] = ("recollection" if historical else "displayed",at)
                    else:
                        counts["unresolved_display_time"] += 1
                for item in snap["data"].get("回环里听见的话_身份与内容未核实",()):
                    ref = snap["refs"][item["依据"]]
                    at = time_of(ref)
                    # A snapshot may contain background evidence omitted
                    # by a focused prompt. Do not credit an unused field.
                    if at is not None and item.get("暂定转写"):
                        text = json.dumps(item["暂定转写"],ensure_ascii=False)
                        if '"暂定转写":'+text in working["prompt"]:
                            channels[ref] = ("speech",at)
                current[obj["turn"]] = channels
                starts[obj["turn"]] = obj["at"]/1.e6
            elif code=="inference" and obj["op"]=="plan":
                info = obj["result"]
                if not info.get("context") or obj["cancelled"]:
                    counts["unavailable_or_cancelled"] += 1
                    continue
                device = info["output_device"]
                done = obj["delivered"]/1.e6
                record("plan."+device,obj["asked"]/1.e6,done)
                for ref,(stage,at) in current.get(obj["turn"],{}).items():
                    frequencies[stage][ref] += 1
                    if frequencies[stage][ref]==1:
                        record(stage+".first_request",at,starts[obj["turn"]])
                        record(stage+".first_response",at,done)
                    record(stage+".response."+device,at,done)
            elif code=="end":
                current.pop(obj["turn"],None)
                starts.pop(obj["turn"],None)
    return dict(after=after,through=stop,seconds={k:distribution(batch)
                      for k,batch in elapsed.items()},counts=dict(counts),
                stream_spans=intervals((v["start"],v["end"]) for v in streams.values()),
                audio_coverage=intervals(heard))


def report(root,after=0):
    path = Path(root)/"control.sqlite3"
    if path.is_symlink() or not path.is_file():
        raise PermissionError("an existing local ledger is required")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        return timing(db,after)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--after",type=int,default=0)
    print(json.dumps(report(**vars(cli.parse_args())),ensure_ascii=False,sort_keys=True))
