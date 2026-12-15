"""Close the loop between the neutral world forecast, measured needs and attention.

Use the owner's ordinary observations. Counters are a materialized view of
the same history. A reconstructed baseline never counts as a live forecast.
No simulated damage, automatic maintenance, new tools, or instance access.
"""
from collections import deque
import math

import numpy as np

from . import homeostasis,physiology


VERSION = "measured-context/1"
LIMITS = dict(homeostasis.BOUND)
LIMITS[("headroom","memory-cgroup","bytes")] = 1536*physiology.MIB


def activation(a,b):
    """First channel of optics.compare on the two actual 160x100 fields."""
    def cells(field):
        return np.frombuffer(field,np.uint8).reshape(10,10,16,10,3).astype(np.int16)
    variation = np.abs(cells(b)-cells(a)).mean(axis=(1,3,4))
    return float(np.minimum(variation*(30./255.),1.).mean())


class Scale:
    """Causal magnitude calibration on comparable, already resolved horizons."""
    def __init__(self):
        self.history = deque(maxlen=128)
        self.last = None

    def observe(self,uid,visual,field,past=None):
        current = visual.get("predicted_change")
        if field is None or current is None or not visual.get("prediction"):
            self.last = None
            return None
        assessment = dict(raw=current,horizon=visual["horizon"],id=uid)
        prev = self.last
        if (prev and visual.get("live") and not visual.get("gap")
                and visual.get("prior")==prev["hash"] and visual.get("elapsed") is not None):
            before = prev["readout"]
            duration = visual["elapsed"]
            actual = activation(prev["field"],field)
            matched = abs(duration-before["horizon"])<=before["horizon"]*.20
            outcome = dict(previous=before["id"],measured=actual,actual_s=duration,
                           prior=before["raw"],matched=matched)
            if matched:
                if prev["issued"] and before.get("adjusted") is not None:
                    outcome.update(earlier_adjusted=before["adjusted"],
                                   residual=actual-before["adjusted"])
                # Observed ranks stay small under ties. A constant prediction
                # or a recurring cursor blink is not evidence of new meaning.
                if len(self.history)>=8:
                    outcome["rarity"] = sum(v<actual for _,v in self.history)/len(self.history)
                self.history.append((before["raw"],actual))
            assessment["settled"] = outcome
        n = len(self.history)
        mass = sum(p for p,_ in self.history)
        assessment["n"] = n
        if n>=8 and mass>1.e-8:
            assessment["adjusted"] = min(1.,current*sum(v for _,v in self.history)/mass)
        # Old-camera replays may calibrate future predictions. They must
        # never be reported as having delivered an adjusted prediction then.
        self.last = dict(field=field,hash=visual["prediction"],readout=assessment,
                         issued=past is None or past.get("version")==VERSION)
        return assessment


class Exposure:
    """Follow each non-overlapping warning to measured values over its horizon.

    The trend is an extrapolation from recent slopes. Its fraction is not
    an event probability. A delayed collection or gap invalidates the trial.
    """
    def __init__(self):
        self.watching = None
        self.past = deque(maxlen=64)

    def observe(self,uid,measured,trend):
        at = measured.observed_us/1.e6
        val = measured.value
        if measured.coverage!=1. or measured.kind!="measured":
            self.watching = None
            return dict(status="missing")
        w = self.watching
        resolved = None
        if w and (at<=w["last"] or at-w["last"]>w["horizon"]/4.
                  or trend["floor"]!=w["floor"]):
            w = self.watching = None
        if w:
            w["last"] = at
            if at<=w["until"]:
                w["lowest"] = min(w["lowest"],val) if w["lowest"] is not None else val
                w["count"] += 1
            if at>=w["until"]:
                if w["count"]>=3:
                    hit = w["lowest"]<=w["floor"]
                    self.past.append(hit)
                    resolved = dict(origin=w["origin"],count=w["count"],lowest=w["lowest"],hit=hit)
                self.watching = None
        if not self.watching and trend["status"]=="exposed":
            self.watching = dict(origin=uid,last=at,until=at+trend["horizon"],
                       horizon=trend["horizon"],floor=trend["floor"],lowest=None,count=0)
        return dict(status=trend["status"],n=len(self.past),hit=sum(self.past),
                    measured=val,slopes=trend["steps"],fraction=trend["fraction"],
                    horizon=trend["horizon"],floor=trend["floor"],resolved=resolved)


class Feedback:
    def __init__(self):
        self.scene = Scale()
        self.safety = {key:Exposure() for key in LIMITS}

    def observe(self,condition,field,vitals,replay=False):
        if condition["recorded"]:
            self.scene.last = None
            for tracker in self.safety.values():
                tracker.watching = None
            return None
        uid = condition["uid"]
        saved = condition.get("feedback",{}) if replay else None
        assessment = self.scene.observe(uid,condition["snapshot"],field,saved)
        resources = {}
        for key,tracker in self.safety.items():
            value = next(x for x in vitals if (x.metric,x.scope,x.unit)==key)
            resources[key[0]] = tracker.observe(uid,value,condition["trends"][key[0]])
        state = dict(version=VERSION,scene=assessment,resources=resources)
        if saved and saved.get("version")==VERSION and saved!=state:
            raise ValueError("measurement history failed reconstruction")
        return state


def reading(condition,data,name):
    """Compact evidence stays in the prompt even with an isolated visual focus."""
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
