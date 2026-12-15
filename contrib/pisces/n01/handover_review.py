"""Read-only check of authority, delivered observations, leases and recovery.

No inference or effects are issued. Aggregate results omit prompts, text,
pictures, paths, user identifiers and operator messages. Check a short
verified prefix while live, or include a numerical reconstruction at rest.
"""
import argparse
from bisect import bisect_right
from collections import Counter,deque
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from . import accelerator,activities as a,av_outcomes,operations,reappraisal,regulation,visual_memory as visuals
from . import av_state,sensory
from .conjecture import canonical,digest
from .trajectory import materialize


def archived_reading(condition,data,name):
    """Reproduce the retired v1 display only for verification of already sealed turns."""
    import math
    from .regulation import LIMITS,VERSION,physiology
    if not condition or condition.get("recorded") or not condition.get("feedback"):
        return None
    fb = condition["feedback"]
    scene = fb.get("scene")
    rec = "situation:"+condition["uid"]
    label = name(rec)
    sense = data.get("持续观察") or {}
    note = dict(依据=label,距采样秒=sense.get("距今秒"))
    # New readings here come from vitals on the same history entry.
    urgency = 0.
    if scene:
        forecast = dict(未来秒=scene["horizon"],原始估计=round(scene["raw"],5))
        if "adjusted" in scene:
            forecast.update(校正后=round(scene["adjusted"],7),校正样本=scene["n"])
        outcome = scene.get("settled")
        if outcome:
            forecast.update(上段实测=round(outcome["measured"],7),上段秒=round(outcome["actual_s"],2))
            if outcome.get("earlier_adjusted") is not None:
                forecast.update(上段校正预期=round(outcome["earlier_adjusted"],7))
                risk = outcome.get("rarity",0)
                # A rank alone need not be a surprise: also require a mismatch.
                target = outcome["earlier_adjusted"]
                error = abs(outcome["residual"])/(target+abs(outcome["residual"])+1.e-7)
                urgency = max(urgency,1.7*risk**8*error)
        elif sense.get("中断"):
            forecast.update(上段="覆盖中断")
        note["缩略全景变化强度估计_非语义"] = forecast
    else:
        note["缩略全景变化强度估计_非语义"] = "缺测"
    room = {}
    for key,limit in LIMITS.items():
        metric = key[0]
        sample = fb["resources"][metric]
        val = sample.get("measured")
        label_text = "内存" if metric=="headroom" else "磁盘"
        room[label_text] = None if val is None else round(val/physiology.MIB)
        if val is None:
            urgency = max(urgency,1.55)
            continue
        urgency = max(urgency,1.8*(limit/max(limit,val))**3)
        if sample["status"]=="exposed" and sample["slopes"]:
            note[label_text+"短期趋势_非实况"] = dict(外推秒=sample["horizon"],
                预警线MiB=round(sample["floor"]/physiology.MIB),
                可能越线斜率数=round(sample["fraction"]*sample["slopes"]),
                总斜率数=sample["slopes"],曾跟踪预警=sample["n"],随后采到越线=sample["hit"])
        if sample.get("resolved"):
            post = sample["resolved"]
            note[label_text+"上次预警的后续采样"] = dict(次数=post["count"],
                        最低MiB=round(post["lowest"]/physiology.MIB),观察到越线=post["hit"])
    note["实测余量MiB"] = room
    cost = data.get("决策开销") or {}
    if cost:
        note["上次思考秒"] = cost["上次决策秒"]
        note["上次推理设备"] = data.get("上次实际决策设备")
        duration,usual = cost["上次决策秒"],cost["典型计算秒"]
        if usual and cost["最近完成次数"]>=4:
            urgency = max(urgency,1.6*(1.-math.exp(-max(0.,duration/usual-1.)/2.)))
    return dict(source=rec,version=VERSION,ref=label,visible=note,salience=round(urgency,5))


def during(stamps,intervals):
    """Membership of deliveries in any request, including equal endpoints."""
    if not intervals:
        return 0
    starts,ends = [],[]
    for start,end in sorted(intervals):
        if end<start:
            raise ValueError("time reversed within inference")
        starts.append(start)
        ends.append(max(end,ends[-1]) if ends else end)
    return sum(1 for t in stamps if (i:=bisect_right(starts,t)) and ends[i-1]>=t)


def check_math(turn,codes,impressions):
    data = turn["result"]
    report = turn["report"]
    frames = [impressions[c] for c in codes]
    if report.get("route")==accelerator.PROTOCOL:
        remote = turn["service"]
        if (data.get("pixels")!=[f["view"] for f in frames]
                or len(data.get("imprints",[]))!=len(frames)
                or data["input_device"]!="cuda:0" or data["output_device"]!="cuda:0"
                or not remote or remote["parameter_devices"]!=["cuda:0"] or remote["trainable"]):
            raise ValueError("accelerated decision unbound from current visual input")
        return "remote_pixels"
    if (any(f.get("kind")=="reduced" for f in frames)
            or data["imprints"]!=[f["desc"]["seal"] for f in frames]):
        raise ValueError("local generation unbound from stored visual state")
    return "local_codes"


def check_comparison(db,impressions,receipts,context,codes):
    binding = context.get("visual_readout")
    if not binding:
        return False
    if binding["version"]!=visuals.VERSION or not codes or binding["recent"]!=codes[0]:
        raise ValueError("unbound visual readout")
    left,right = binding["older"],binding["recent"]
    pair = binding["receipts"]
    if len(pair)!=2 or pair[1]!=context["last"] or pair[0]==pair[1]:
        raise ValueError("missing comparison source")
    def receipt(ref):
        return receipts[ref.removeprefix("receipt:")]["picture"]
    for ref,code in zip(pair,[left,right]):
        if receipt(ref)!=receipt(impressions[code]["source"]):
            raise ValueError("different underlying image")
    from types import SimpleNamespace
    derived = visuals.compare(SimpleNamespace(db=db,read=impressions.__getitem__),left,right)
    shown = context["data"]["神经视觉记忆比较"].copy()
    refs = [context["refs"][shown.pop(k)] for k in ("较早画面","最近画面")]
    if refs!=pair or shown!=derived:
        raise ValueError("misattributed neural readout")
    return True


def check(db,root):
    boots,plans,offers,orders,executed,closed = {},{},{},{},{},{}
    terminal,stages,timings = Counter(),Counter(),[]
    starts,observations,controls,work = set(),[],[],{}
    requests = {}
    prior = first = latest = None
    devices,turns,actors,operations_used = Counter(),Counter(),Counter(),Counter()
    before = None
    data_devices = Counter()
    reattached = used_state = reused_activity = pictures = sensor_updates = visual_reads = 0
    states,information = {},{}
    new_inputs,recorded = 0,0
    phase = None
    old_head = None
    now_epoch = None
    deadline_count = 0
    completed_turns = 0
    evidence_count = 0
    sequence = 0
    recoveries = 0
    version = None
    impressions,inputs,routes = {},{},Counter()
    comparisons = skipped_wakes = 0
    mental = Counter()
    writings,readings,corrected = {},{},set()
    observations_by_source = {}
    revisits = 0
    feedback,forecasts,observed = {},{},deque(maxlen=384)
    delivery = Counter()
    for seq,kind,value in db.execute("SELECT seq,kind,body FROM audit ORDER BY seq"):
        row=json.loads(value)
        if kind=="startup":
            now_epoch = row["epoch"]
        if kind=="inherited":
            prior=row
            old_head=digest(prior)
        if kind=="sensory":
            if row.get("received"):
                observations.append(row["received"])
            recorded += int(row["recorded"])
            new_inputs += int(not row["recorded"])
        if kind!="neural":
            continue
        if row["parent"]!=(old_head or "0"*64) or row["i"]!=sequence:
            raise ValueError("interrupted life history")
        old_head = digest(row)
        sequence += 1
        call = json.loads(materialize(db,row["payload"]))
        if call[0]!=row["operation"]:
            raise ValueError("unbound operation")
        if call[0]=="observe":
            sensor_updates += 1
        if first and call[0] in ("release","outlook"):
            raise ValueError("unowned effect or candidate training on writer")
        if call[0]!="intake":
            continue
        e = call[1]
        node,service = e["uid"],e["speaker"]
        if service==av_state.DERIVED:
            item = json.loads(e["content"])
            if item.get("kind")=="vision":
                observations_by_source[node] = sensory.root_key(item["capture_source"],item["sample"])
        elif service==a.REPORT:
            observations_by_source[node] = json.loads(e["content"])["order"]
        if service=="sensory-inference/1":
            observation = json.loads(e["content"])
            if observation.get("feedback"):
                feedback[node] = observation
        if service==av_outcomes.VERSION:
            row = json.loads(e["content"])
            key = row["receipt"].removeprefix("receipt:")
            expected = forecasts.pop(key)
            if (node!="seen:"+row["receipt"] or e["kind"]!="derived" or
                    row!=expected or e["based_on"]!=[row["before"]["origin"],row["receipt"]]):
                raise ValueError("the visual outcome does not reproduce")
            observed.append(row)
            delivery["aligned_outcomes"] += 1
            delivery["scored"] += int(row["scores"]["center"] is not None)
            continue
        if service in (a.ACTOR,a.INNER):
            writings[node] = json.loads(e["content"])
        if service in (reappraisal.VERSION,reappraisal.REVISION):
            part = json.loads(e["content"])
            author = part["author"]
            statement = writings[author]
            context = work[statement["turn"]]["context"]
            old = reappraisal.target(statement["request"],context)
            withdrawn = reappraisal.targets(statement["request"],context)
            if service==reappraisal.VERSION:
                field = part["field"]
                if (node!=reappraisal.claim(author,field) or field not in reappraisal.FIELDS
                        or statement["request"][field]!=part["text"] or e["kind"]!="derived"
                        or e["based_on"]!=(statement["refs"] or [statement["turn"]])
                        or part["corrects"]!=old):
                    raise ValueError("unbound personal judgement")
                readings[node] = part
            elif (not old or any(k not in readings or k in corrected for k in withdrawn)
                  or part["earlier"]!=old or e["kind"]!="receipt"
                  or e["cuts"]!=[dict(origin=k,from_time=None) for k in withdrawn]
                  or statement["request"].get("tool")):
                raise ValueError("withdrawal is not bound to an earlier reading")
            else:
                corrected.update(withdrawn)
            continue
        if service==visuals.PIXELS:
            content = json.loads(e["content"])
            visuals.verify_pixels(db,node,content)
            impressions[node] = content
            pictures += 1
        if service==visuals.VERSION:
            content = json.loads(e["content"])
            visuals.worker.decode_state(content["desc"],materialize(db,content["code"]))
            impressions[node] = content
            pictures += 1
        if service not in (a.CONTROL,a.LANGUAGE,a.ACTOR,a.INNER,a.REPORT,a.VERSION,a.MEMORY):
            continue
        x = json.loads(e["content"])
        label = x.get("kind",service)
        if service==a.CONTROL:
            if label=="boot":
                first = first or now_epoch
                if x["epoch"]!=now_epoch or x["prior"]!=row["parent"]:
                    raise ValueError("wrong owner or missing boundary")
                boots[now_epoch] = x
            if label in ("pause","resume","stop","deadline"):
                controls.append(row["when"])
                deadline_count += int(label=="deadline")
            if label=="prepared":
                if x["id"] in orders or x["proposal"] not in plans or x["owner"]!=now_epoch:
                    raise ValueError("no unique authority")
                authored = plans[x["proposal"]]
                snap = work[authored["turn"]]["context"]
                args,refs = a.dispatchable(authored["request"],snap)
                if (x["tool"]!=authored["request"]["tool"] or args!=x["args"] or x["refs"]!=refs
                      or x["id"]!=authored["planned"] or x["control"]!=authored["control"]):
                    raise ValueError("model parameters changed at release")
                if x.get("vision"):
                    cue = av_outcomes.validate(snap)
                    source = cue["source"]
                    shots = {} if source.startswith("sense:") else {
                        source:closed[source.removeprefix("receipt:")]}
                    prepared = av_outcomes.prepare(db,snap,shots,authored["request"])
                    before = prepared[0]
                    before["inside"] = av_outcomes.neighborhood_of_action(
                        before["rect"],authored["request"],args)
                    at = x["prepared"]
                    before["prediction"] = av_outcomes.forecast(
                        before,at,av_outcomes.distinct(observed,at))
                    if before!=x["vision"]:
                        raise ValueError("visual prediction was not based on prior observations")
                    forecasts[x["id"]] = prepared
                    delivery["before_release"] += 1
                orders[x["id"]] = x
            if label=="issued":
                if (x["id"] not in orders or x["id"] in executed or x["id"] in closed
                        or x["owner"]!=now_epoch or x["issued"]<x["prepared"] or
                        dict(orders[x["id"]],kind="issued",issued=x["issued"])!=x):
                    raise ValueError("duplicate or stale dispatch")
                executed[x["id"]] = x
        elif service==a.LANGUAGE:
            if label=="started":
                starts.add(node)
            elif label=="end":
                # Lost processes are reconciled on the next boot. The time
                # the previous process actually stopped is then unknown.
                if x["turn"] not in starts:
                    raise ValueError("unknown or already closed cognitive turn")
                starts.remove(x["turn"])
                terminal[x["status"]] += 1
                completed_turns += 1
            elif label=="working":
                q = json.loads(materialize(db,x["request"]))
                if digest(q["prompt"])!=x["prompt"]:
                    raise ValueError("different working set")
                work[x["turn"]] = q
                requests[x["turn"]] = x["request"]
                inputs[x["turn"]] = x["codes"]
                snap = q["context"]
                reappraisal.verify(snap,x["codes"],impressions.__getitem__)
                if snap.get("grounding"):
                    g = snap["grounding"]
                    ref = snap["refs"][g["ref"]]
                    render = archived_reading if g["version"]==regulation.VERSION else regulation.reading
                    expected = render(feedback[ref],snap["data"],lambda k:g["ref"])
                    if (ref!=g["source"] or g!=expected or canonical(g["visible"]) not in q["prompt"]):
                        raise ValueError("world and body evidence did not reach the prompt")
                    delivery["grounded_prompts"] += 1
                if snap.get("action_history"):
                    if canonical(snap["action_history"]) in q["prompt"]:
                        delivery["history_presented"] += 1
                    elif (snap.get("middle") and
                          snap.get("condensation")=="repeated background and older statistics"):
                        delivery["history_deferred"] += 1
                    else:
                        raise ValueError("earlier visual consequences did not reach the prompt")
                if snap.get("reviews"):
                    # Check the actual rows presented, not the surrounding
                    # version-dependent instructions. The whole prompt is
                    # verified separately against the sealed model input.
                    if reappraisal.alternatives(snap) not in q["prompt"]:
                        raise ValueError("alternatives not presented")
                    revisits += 1
                    for item in snap["reviews"].values():
                        old = item["uid"]
                        part = readings[old]
                        seen = item["visible"]
                        if seen.get("来自回忆"):
                            label = seen["来自回忆"]
                            if (old in corrected or seen["当时写下"]!=part["text"]
                                    or seen["类别"]!=part["field"]
                                    or snap["refs"].get(label)!=part["author"]
                                    or label not in snap["evoked"]):
                                raise ValueError("recall is not the original attributed statement")
                            continue
                        if seen.get("来自旧观察"):
                            # A past statement evoked by a matched transition
                            # is distinct from an identical screen crop.
                            label = seen["来自旧观察"]
                            matches = snap["meaning"]["consequences"]["matches"]
                            pair = {"w"+str(j):p for j,p in enumerate(matches,1)}[label]
                            sources = {pair["before"],pair["after"]}
                            sources.update(observations_by_source[s] for s in list(sources)
                                           if s in observations_by_source)
                            links = snap["analogues"][label]["当时的关联解释"]
                            if (old in corrected or seen["当时写下"]!=part["text"]
                                    or seen["类别"]!=part["field"] or part["field"]!="idea"
                                    or snap["refs"][label]!=pair["after"] or pair["available"]>=snap["when"]
                                    or not any(snap["refs"][k]==old and k in snap["theories"] for k in links)
                                    or sources.isdisjoint([part["author"],*writings[part["author"]]["refs"]])):
                                raise ValueError("theory recall not based on its observation")
                            delivery["analogous_sources"] += 1
                            continue
                        display = snap["shown"][seen["当前图号"]-1]
                        earlier = writings[part["author"]]
                        prior_display = work[earlier["turn"]]["context"]["shown"]
                        if seen.get("相同画面在当时的图号"):
                            prior_display = [prior_display[seen["相同画面在当时的图号"]-1]]
                        if (old in corrected or seen["当时写下"]!=a.clean(part["text"],160)
                                or seen["当前画面依据"]!=display["ref"]
                                or reappraisal.key(display) not in {reappraisal.key(f) for f in prior_display}):
                            raise ValueError("recalled reading concerns a different image")
                comparisons += check_comparison(db,impressions,closed,q["context"],x["codes"])
                if x["state"] is not None and q["context"]["data"].get("持续观察"):
                    used_state += 1
                visual_reads += len(x["codes"])
                if q["context"]["last"]:
                    reused_activity += 1
            elif label=="inference":
                stages[x["op"]] += 1
                if x["service"]:
                    desc=x["service"]
                    devices[desc["embedding"]+"/"+desc["dtype"]]+=1
                if x["op"]=="plan":
                    y=x["result"]
                    if work.get(x["turn"],{}).get("context",{}).get("middle"):
                        from .native_memory import verify_segment
                        part = verify_segment(db,x,work[x["turn"]],requests[x["turn"]])
                        delivery["segments"] += 1
                        delivery["native_ranges"] += len(part["presented"])
                        delivery["retained_writes"] += int(bool(part["provisional_write"]))
                    timings.append((x["asked"],x["delivered"]))
                    if "input_device" in y:
                        data_devices[y["input_device"]+"/"+y["output_device"]]+=1
                    if not x["cancelled"] and y.get("context"):
                        if y["context"]!=digest(work[x["turn"]]["prompt"]):
                            raise ValueError("context not read by model")
                        expected = work[x["turn"]]["context"].get("sampling")
                        if expected!=y.get("sampling"):
                            raise ValueError("sampling receipt disagrees with the frozen request")
                        if expected:
                            delivery["sampled_generations"] += 1
                        if work[x["turn"]]["context"].get("answer_format")!=y.get("answer_format"):
                            raise ValueError("answer schema differs from the actual working set")
                        if y.get("answer_format"):
                            delivery["structured_answers"] += 1
                        if "answer_start" in y:
                            start = y["answer_start"]
                            if type(start)!=int or not 0<=start<=y["tokens"][1]:
                                raise ValueError("answer span outside decoder output")
                            delivery["late_boundaries"] += int(start>0)
                        routes[check_math(x,inputs[x["turn"]],impressions)] += 1
                        if work[x["turn"]]["context"].get("grounding"):
                            delivery["grounded_generations"] += 1
                        offers[x["turn"]]=x
        elif service==a.INNER:
            prior_offer = offers.get(x["turn"])
            if not prior_offer or prior_offer["delivered"]>x["produced"] or x["request"].get("tool"):
                raise ValueError("unbound internal update")
            _,refs = a.dispatchable(x["request"],work[x["turn"]]["context"])
            if refs!=x["refs"]:
                raise ValueError("different internal references")
            mental[x["kind"]] += 1
        elif service==a.ACTOR:
            if x["turn"] not in offers or offers[x["turn"]]["delivered"]>x["produced"]:
                raise ValueError("unattested actor")
            plans[node] = x
            actors[x["request"]["tool"]] += 1
            evidence_count += int(bool(x["request"].get("refs")))
        elif service==a.REPORT:
            key=x["effect"]
            if key in closed or key not in orders or x["tool"]!=orders[key]["tool"]:
                raise ValueError("unexpected receipt")
            if x["status"] in ("confirmed","partial") and key not in executed:
                raise ValueError("phantom action")
            if orders[key].get("contract"):
                from .desktop_input import receipt_ok
                bound = orders[key].get("prospect")
                if (not bound or digest(bound)!=x.get("prediction")
                        or bound["parameters"]!=digest([x["tool"],orders[key]["args"]])
                        or bound.get("made",0)>orders[key]["prepared"]):
                    raise ValueError("prediction not bound to the actual proposal")
                if "sequence" in x["result"]:
                    evidence = x["result"]["sequence"]
                    if x.get("full_result"):
                        original = json.loads(materialize(db,x["full_result"]))["sequence"]
                        check = {k:v for k,v in original.items() if k!="events"}
                        if dict(check,event_digest=digest(original["events"]))!=evidence:
                            raise ValueError("input prefix summary changed")
                        evidence = original
                    status = receipt_ok(operations.desktop_spec(orders[key]),evidence)
                    reported = "confirmed" if status=="ok" else status
                    if x["status"]!="unknown" and reported!=x["status"]:
                        raise ValueError("wrong prefix status")
                    delivery["input_prefix"] += evidence["confirmed"]
                    delivery["held_suffix"] += len(evidence["unsent"])
                elif x["tool"] in ("keys","mouse") and x["status"] in ("confirmed","partial"):
                    raise ValueError("no event-level input evidence")
            if x.get("actual_start") is not None and not (
                    executed[key]["issued"]<=x["actual_start"]<=x["actual_end"]<=x["arrived"]):
                raise ValueError("inconsistent effect time")
            if key in executed and x["tool"] in operations.WRITES and x["status"]=="confirmed":
                if operations.confirm_note(root,executed[key]) is None:
                    raise ValueError("missing durable writing")
            if x.get("picture"):
                visuals.retrieve(db,x["picture"])
            if key in forecasts:
                measured = av_outcomes.trial(db,forecasts.pop(key),node,x)
                if measured:
                    forecasts[key] = measured
            recoveries += int(x["source"]=="reconciliation")
            operations_used[x["status"]] += 1
            closed[key]=x
        elif service==a.VERSION:
            prev = states.get(x["id"])
            if x["revision"]!=(prev["revision"]+1 if prev else 1):
                raise ValueError("activity discontinuity")
            if x["last"] and x["last"].removeprefix("receipt:") not in closed:
                raise ValueError("activity refers to a missing result")
            states[x["id"]] = x
            phase=x["phase"]
            skipped_wakes += sum(e["count"] for e in x.get("already_observed_without_wake",{}).values())
    if forecasts.keys() & closed.keys():
        raise ValueError("a comparable visual receipt has no measurement")
    indexed = db.execute("SELECT count(*) FROM candidates").fetchone()[0]
    return dict(history_calls=sequence,base_pairs=prior["pairs"] if prior else 0,
        inherited_events=prior["events"] if prior else 0,boot_count=len(boots),last_epoch=now_epoch,
        legacy_candidates=indexed,operations=dict(stages),services=dict(devices),computations=dict(data_devices),
        observed_during_generation=during(observations,timings),
        control_during_generation=during(controls,timings),
        bound_inferences=dict(routes),comparisons_reproduced=comparisons,queued_not_woken=skipped_wakes,
        received_inputs=new_inputs,supplemental_inputs=recorded,scene_updates=sensor_updates,
        deadlines=deadline_count,visual_writes=pictures,visual_reads=visual_reads,
        contexts_with_dynamics=used_state,contexts_with_outcome=reused_activity,
        completed_turns=completed_turns,explicit_references=evidence_count,
        generation_wall_s=round(sum(r-l for l,r in timings)/1e6,3),turns=dict(terminal),
        actions=dict(actors),workspace_updates=dict(mental),prepared=len(orders),
        personal_readings=len(readings),alternative_views=revisits,corrections=len(corrected),
        sensor_delivery=dict(delivery),
        issued=len(executed),settled=dict(operations_used),
        open_effects=len(orders.keys()-closed.keys()),reconciled=recoveries,phase=phase,
        double_issues=0,redispatched_by_audit=0)


def review(root,rebuild=False):
    path = root/"control.sqlite3"
    if root.stat().st_mode&0o077 or path.is_symlink():
        raise PermissionError("private history only")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        answer = check(db,root)
        if rebuild:
            import torch
            from .normal_review import open_log,published_projection
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            answer["projected"] = published_projection(db,root)
            log,eye,_ = open_log(db,root)
            answer["history_length"] = log.history.version
            if log.calls!=answer["history_calls"] or log.session.owner.observations!=answer["scene_updates"]:
                raise ValueError("neural observation count mismatch")
            answer["neural_reconstruction"] = True
        return answer


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--rebuild",action="store_true")
    print(canonical(review(**vars(cli.parse_args()))))
