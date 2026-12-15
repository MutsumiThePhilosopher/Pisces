"""Cue -> actual encounter -> recorded activity. Read only, never re-enact.

The durable snapshot is the same versioned working set that was sent to
the model. A later reflection is allowed to annotate it with its *own*
time, never to backdate an interpretation to a frame.
"""
from collections import OrderedDict,deque
from dataclasses import dataclass
import json
import math

import numpy as np

from . import activities as a
from .av_assets import VISION,SOUND,VOICE,REVIEW
from .av_features import decode
from .av_state import DERIVED,VERSION
from .trajectory import materialize


@dataclass(frozen=True)
class Contact:
    uid: str
    space: str
    vector: object
    when: float
    seal: str|None
    regions: tuple = ()


def contact(log,uid):
    row = log.read(uid)
    when = row["captured"]
    if row["kind"]=="transcript" and row["encoder"] in (VOICE,REVIEW):
        if not row["final"] or len(row["text"])<3:
            return None
        text = "".join(row["text"].lower().split())
        tokens = frozenset(text[i:i+2] for i in range(len(text)-1))
        return Contact(uid,VOICE,tokens,when,None)
    if row["encoder"] not in (VISION,SOUND) or not row.get("features"):
        return None
    raw = json.loads(materialize(log.db,row["features"]))
    if row["encoder"]==VISION:
        return Contact(uid,VISION+"/"+row["view"],decode(raw["vector"],384),when,row["pixels"],
                       tuple(decode(p["vector"],384) for p in raw["local"]))
    return Contact(uid,SOUND,decode(raw["vector"],768),when,row["waveform"],
                   tuple(decode(s,768) for s in raw["strips"]))


def similarity(first,other):
    if first.space!=other.space:
        return None
    x,y = first.vector,other.vector
    if first.space==VOICE:
        return len(x&y)/max(1,len(x|y))
    score = float(x@y)
    if first.regions and len(first.regions)==len(other.regions):
        local = [float(i@j) for i,j in zip(first.regions,other.regions)]
        # Compare the time-ordered sound pattern or spatial subdivisions
        # within its own encoder. Don't let a single background patch win.
        score = .6*score+.4*float(np.mean(local))
    return min(1.,score)


class Experiences:
    """Rebuildable hot index over genuine work snapshots, including empty turns."""
    def __init__(self,log):
        from .av_focus import Focus
        from .av_overlap import Surfaces
        from .reappraisal import Readings
        self.readings = Readings(log)
        self.focus = Focus(log)
        self.surfaces = Surfaces(log)
        self.log = log
        self.episodes = OrderedDict()
        self.cues = OrderedDict()
        self.notes = {}
        self.activated = deque(maxlen=8)
        self.past = {}
        for item in log.history.events:
            if item.speaker in (a.INNER,a.ACTOR):
                self.annotate(item.uid,json.loads(item.content))
            if item.speaker==a.LANGUAGE and item.uid.startswith("working:"):
                working = json.loads(item.content)
                if not working.get("perception"):
                    continue
                request = json.loads(materialize(log.db,working["request"]))
                self.bind(working["turn"],request["context"],working["request"],working.get("codes",()))

    def cue(self,uid):
        if uid not in self.cues:
            self.cues[uid] = contact(self.log,uid)
            if len(self.cues)>2048:
                self.cues.popitem(last=False)
        self.cues.move_to_end(uid)
        return self.cues[uid]

    def bind(self,turn,snap,request,codes=()):
        av = snap.get("perception")
        if not av or av.get("version")!=VERSION:
            return
        self.focus.bound(snap)
        self.readings.bind(turn,snap,codes)
        self.surfaces.bind(snap,codes)
        refs = tuple(av["contacts"])
        state = dict(episode="episode:"+turn,turn=turn,time=snap["when"],history=snap["history"],
                     model=snap["model"],world=snap["visual"],state=snap["state"],request=request,
                     activity=snap["activity"],revision=snap["version"],contacts=refs,
                     earlier=next(reversed(self.episodes),None))
        self.episodes[turn] = state
        for ref in refs:
            self.past.setdefault(ref,turn)
        if av.get("recalled"):
            self.activated.append(av["recalled"])
        if len(self.episodes)>1536:
            key,old = self.episodes.popitem(last=False)
            self.notes.pop(key,None)
            for ref in old["contacts"]:
                if self.past.get(ref)==key:
                    del self.past[ref]
                    for newer,row in self.episodes.items():
                        if ref in row["contacts"]:
                            self.past[ref] = newer
                            break

    def annotate(self,uid,row):
        self.readings.annotate(uid,row)
        self.focus.considered(row,uid)
        if row["turn"] in self.episodes and any(row["request"].get(k) for k in a.TEXT):
            self.notes[row["turn"]] = uid
            for ref in self.episodes[row["turn"]]["contacts"]:
                # A written observation which actually cited this contact
                # is a better address than a later passive re-presentation.
                earlier = self.past.get(ref)
                note = self.notes.get(earlier)
                if ref in row["refs"] and (not note or ref not in self.log.read(note)["refs"]):
                    self.past[ref] = row["turn"]

    def query(self,refs,at):
        h = self.log.history
        matches = {}
        for ref in refs:
            live = self.cue(ref)
            if live is None:
                continue
            compared = []
            for uid,turn in self.past.items():
                if uid in refs or not h.available(uid,at):
                    continue
                past = self.cue(uid)
                if past is None or live.when-past.when<=2:
                    continue
                score = similarity(live,past)
                if score is not None:
                    compared.append((score,turn,uid))
            if not compared:
                continue
            # Similarity is not confidence. Common backgrounds produce a weak
            # familiarity signal even when their raw cosine is near one.
            threshold = .62 if live.space==VOICE else .80
            frequent = sum(s>=.96 for s,_,_ in compared)/len(compared)
            for score,turn,uid in sorted(compared,reverse=True)[:16]:
                if score<threshold:
                    break
                evidence = dict(now=ref,past=uid,space=live.space,similarity=round(score,5),
                                prevalence=round(frequent,5))
                value = score*(1-.58*frequent)
                if turn in self.activated:
                    value *= .55
                prior = matches.setdefault(turn,{})
                old = prior.get(live.space)
                if old is None or old[0]<value:
                    prior[live.space] = (value,evidence)
        ranked = []
        for turn,groups in matches.items():
            values = sorted(groups.values(),key=lambda x:-x[0])
            # Rank within each index first. Multiple cues may raise search
            # priority, never multiply independent truth support.
            rank = values[0][0]+.09*min(2,len(values)-1)+.06*(turn in self.notes)
            ranked.append((rank,turn,[v[1] for v in values]))
        return sorted(ranked,reverse=True)[:8]

    def evoke(self,refs,at,activities,name):
        matches = self.query(refs,at)
        if not matches:
            return None,None
        score,turn,hits = matches[0]
        event = self.episodes[turn]
        cue = dict(状态="熟悉尚未定位",通道数=len(hits),相似分数=hits[0]["similarity"],
                   非概率=True,当前依据=name(hits[0]["now"]))
        ambiguous = len(matches)>1 and score-matches[1][0]<.025 and len(hits)==1
        if score<.57 or ambiguous:
            return cue,None
        cue.update(状态="相似经历候选",旧依据=name(hits[0]["past"]),记录=name(turn),
                   距当时秒=round((at-event["time"])/1e6,1),当时活动=event["activity"])
        current = activities.states.get(event["activity"])
        cue["活动现状"] = current.get("phase") if current else None
        note = self.notes.get(turn)
        if note and self.log.history.read(note):
            from .reappraisal import retained
            claim = self.log.read(note)
            valid = all(self.log.history.available(uid,at) for uid in claim["refs"])
            cue.update(后续记录=name(note),记录晚于快照秒=round((claim["produced"]-event["time"])/1e6,2),
                        当时写下={k:a.clean(claim["request"][k],96)
                              for k in ("question","finding","idea","next")
                              if claim["request"].get(k) and
                              retained(self.log.history,note,k,at)},原依据仍有效=valid)
        return cue,turn


def present(brain,now,name):
    """Register only contemporary, non-retired observations in the active snapshot."""
    p,log = brain.percepts,brain.log
    if not p.next:
        return {},None
    seconds = now/1e6
    refs = []
    data = {}
    visual = []
    for scale in ("scene","detail","periphery"):
        row = p.views.get(scale)
        if not row:
            continue
        uid,at,info = row
        if (p.v.source!=brain.eye.stream or not -2<=seconds-at<50
                or not log.history.available(uid,now)):
            continue
        entry = log.read(uid)
        visual.append(dict(依据=name(uid),距采样秒=round(seconds-at,2),范围=entry["rect"],
                           类型=scale,外观偏差=info["residual"],关联未定=info["ambiguous"]))
        if info.get("learned"):
            result = info["learned"]
            visual[-1].update(与前六次都不同=result["unseen"],
                              外观预测命中=result["predicted"],
                              意外度=round(result["surprise"],2))
        refs.append(uid)
    if visual:
        data["视觉外观估计_非读字结果"] = visual
    voices = []
    for (source,_),(uid,_,closed,at) in reversed(p.a.voices.items()):
        if not log.history.available(uid,now):
            continue
        r = log.read(uid)
        if not r["text"] or (seconds-at>90 and log.history.positions[uid]<brain.through):
            continue
        material = dict(依据=name(uid),距采样秒=round(seconds-at,2),声道=source,
                      暂定转写=a.clean(r["text"],220),分段结束=closed,版本=r["version"],
                      中断=r.get("reason") in ("disconnect","gap"))
        if r.get("review_of"):
            material["同一区间整段复听"] = "与分段结果有出入" if r["changed"] else "与分段结果一致"
            if r["changed"]:
                earlier = log.read(r["review_of"])
                material["最初听成_现存疑"] = a.clean(earlier["text"],220)
        voices.append(material)
        refs.append(uid)
        if len(voices)>=3:
            break
    if voices:
        data["回环里听见的话_身份与内容未核实"] = list(reversed(voices))
    sounds = []
    for uid,at,info in reversed(p.a.sounds):
        if not log.history.available(uid,now):
            continue
        if seconds-at>45 and log.history.positions[uid]<brain.through:
            continue
        row = log.read(uid)
        labels = json.loads(materialize(log.db,row["features"]))["candidates"]
        effects = [rect for aid,vid,rect,offset in p.links if aid==uid]
        sounds.append(dict(依据=name(uid),距采样秒=round(seconds-at,2),
                         声音候选非定论=[[i["label"],i["score"]] for i in labels[:2]],
                         同期变化区域不确定有关=effects[-2:],重复时序偏差秒=info["timing_error_s"]))
        refs.append(uid)
        if len(sounds)>=2:
            break
    if sounds:
        data["系统回环_混合声道"] = sounds
    if p.gaps:
        data["近期感知缺口"] = [k for k,v in p.gaps.items() if now-v<60_000_000][-4:]
    recall,recalled = brain.experiences.evoke(refs,now,brain.activities,name)
    if recall:
        data["旧经历线索_不是当下事实"] = recall
    return data,dict(version=VERSION,contacts=refs,recalled=recalled,head=p.tail)
