"""Select *information* for the shared workspace. Not a list of actions.

The initial bids are transparent until we have experience to fit them.
An unresolved thought, a crop, a tentative sound and a remembered episode
can each be foregrounded. No name, phrase or pixel location is privileged.
"""
from collections import Counter,deque
import math
import re

from . import activities as a


def shingles(text):
    clean = re.sub(r"[\s\W_]+","",re.sub(r"\d+","#",text.casefold()))
    return {clean[i:i+3] for i in range(len(clean)-2)}


def affinity(x,y):
    return len(x&y)/max(1,len(x|y))


class Focus:
    def __init__(self):
        from .av_interests import Opportunities
        self.interests = Opportunities()
        self.recent = deque(maxlen=24)
        self.questions = deque(maxlen=12)
        self.pursued = deque(maxlen=24)
        self.seen = deque(maxlen=128)
        self.directed = deque(maxlen=24)
        self.outputs = deque(maxlen=16)
        self.fixation = None
        self.hold = None

    def bound(self,snapshot):
        self.interests.enter(snapshot)
        state = snapshot.get("focus")
        self.hold = self.fixation = None
        if state:
            spot = snapshot.get("detail") or {}
            foreground = state["key"]
            if (not state.get("isolated") and spot.get("sites")
                    and state["material"] and isinstance(state["material"],dict)
                    and state["material"].get("范围")==spot["rect"]):
                foreground = "peripheral/"+foreground
            self.recent.append(foreground)
            if state.get("isolated") and spot.get("sites") and not state.get("pursued"):
                self.fixation = dict(rect=spot["rect"],key=state["key"],
                                     source=spot["ref"],when=snapshot["when"])
        self.seen.extend((snapshot.get("perception") or {}).get("contacts",[]))

    def considered(self,row,uid=None):
        self.interests.record(self.fixation,row,uid)
        x = row["request"]
        pending = x.get("question") or x.get("next")
        if (pending and self.fixation and not x.get("tool") and not x.get("done")
                and self.recurrence(pending)<.9):
            self.hold = dict(self.fixation,pending=a.clean(pending,142))
        self.questions.append(shingles(x.get("question","")+" "+x.get("idea","")))
        self.outputs.append(shingles(x.get("finding","")))
        if x.get("refs"):
            self.directed.extend(row["refs"])
        self.pursued.append(x.get("tool"))

    def recurrence(self,text):
        tokens = shingles(text)
        if not tokens:
            return 0.
        return sum(affinity(tokens,q) for q in self.questions)

    def resume(self,now):
        if self.hold and 0<=now-self.hold["when"]<=240_000_000:
            return self.hold
        return self.interests.bid(now)

    def select(self,snap,labels,frames):
        if not snap.get("perception"):
            return
        data,refs = snap["data"],snap["refs"]
        choices = []

        def candidate(key,origin,material,benefit,cost=0.,ref=None):
            fatigue = sum(1./(1+.35*i) for i,k in enumerate(reversed(self.recent)) if k==key)
            continuity = self.recent and self.recent[-1]==key
            score = (benefit-cost)/math.sqrt(1+fatigue)+(.075 if continuity else 0.)
            if score>0:
                choices.append(dict(key=key,origin=origin,material=material,
                                    score=round(score,5),ref=ref))

        if "新收到的外部资料" in data:
            for item in data["新收到的外部资料"]:
                candidate(refs[item[0]],"新收到的材料",item,4.,ref=item[0])
        receipt = data.get("最近实际回执")
        if receipt and not receipt.get("已经看过"):
            candidate(refs[receipt["编号"]],"上一次操作的真实结果",receipt,3.,ref=receipt["编号"])
        for key in ("回环里听见的话_身份与内容未核实","系统回环_混合声道"):
            for row in data.get(key,()):
                ref = row["依据"]
                uid = refs[ref]
                age = max(0.,row["距采样秒"])
                # A long computation can finish after a whole utterance.
                # First presentation still counts as novel, with its true age.
                discussed = uid in self.directed
                reward = (1.85 if "暂定转写" in row else 1.32)
                reward *= (1. if uid not in self.seen else 1./(1.+age/32.))
                candidate(uid,"系统实际输出的声音，解释仍可修订",row,
                          reward/(1+self.seen.count(uid))**.55,.08 if discussed else 0.,ref)
        old = data.get("旧经历线索_不是当下事实")
        if old and old.get("当时写下"):
            ref = old["记录"]
            previous = old["当时写下"]
            repeats = self.recurrence(previous.get("question","")+" "+previous.get("idea",""))
            repeats += sum(affinity(shingles(previous.get("finding","")),s) for s in self.outputs)
            candidate(refs[ref],"想起的旧经历，保留当时视角",old,
                      (.92 if old.get("原依据仍有效") else .48)/(1+repeats),ref=ref)
        activity = (data.get("当前活动_你先前的打算") or {}).get("当前") or {}
        primary = activity.get("未决") or activity.get("原打算")
        recurrence = self.recurrence((primary or "")+" "+activity.get("假说",""))
        if primary and activity.get("状态")!="finish":
            candidate("thought/"+str(snap["activity"]),"先前留下的疑问或打算",primary,
                      1.1/(1.+recurrence))
        for i,(item,tag) in enumerate(zip(frames,labels),1):
            area = item.get("area") or item.get("point")
            if area:
                age = max(0.,snap["when"]/1e6-area["when"])
                detail = dict(图号=i,范围=area["rect"],距采样秒=round(age,2),依据=tag["ref"])
            else:
                age = 0.
                detail = dict(图号=i,依据=tag["ref"])
            key = "pixels/"+item["view"]
            novelty = (1. if key not in self.recent else .48)
            if item.get("key")=="requested-view":
                value = 2.3
            elif area and area.get("sites"):
                value = 1.08+.15*area["priority"]
                detail["局部形状的屏幕中心坐标"] = area["sites"]
                hold = self.resume(snap["when"])
                if hold and hold["key"]==key and hold["rect"]==area["rect"]:
                    value,novelty = 2.25,1.
                    detail["前次留下_仍未验证"] = hold["pending"]
                    if hold.get("uid"):
                        from .working_memory import select_for_model
                        prior = select_for_model(None,snap,None,hold["uid"],{})
                        detail["上次自己写下的记录"] = prior["ref"]
                        detail["距当时秒"] = round((snap["when"]-hold["when"])/1e6,2)
                        if hold.get("goal_ref"):
                            purpose = select_for_model(None,snap,None,hold["goal_ref"],{})
                            detail.update(自身目标来源=purpose["ref"],我自己提出的目标=hold["goal"],
                                          核对结果="当前采样的局部与当时读过的局部像素相同")
                            if hold.get("progress_ref"):
                                step = select_for_model(None,snap,None,hold["progress_ref"],{})
                                detail.update(查证后自己的想法=hold["progress"],进展来源=step["ref"])
                            if hold.get("interrupted"):
                                detail["后来转向其他事情"] = True
                        value += min(1.,hold["relevance"])
            elif item.get("area"):
                value = .94
            elif item.get("point"):
                value = .87
            else:
                value = .62
            candidate(key,"实际画面",detail,novelty*value/(1+age/80.),.03,tag["ref"])
        if not choices:
            return
        order = sorted(choices,key=lambda x:-x["score"])
        top = order[0]
        snap["focus"] = dict(**top,recurrence=round(recurrence,4),
                             competing=[{k:v[k] for k in ("key","origin","score")} for v in order[1:9]])
        if top["ref"]:
            snap["default_refs"] = list(dict.fromkeys([refs[top["ref"]],*snap["default_refs"]]))[:10]

    def allocate(self,snap,frames):
        """Bind foreground before spending an encoding slot on each view.

        Preserve any requested observation. Competing imagery stays available
        in the real-time field but need not drown out a small detail or speech.
        """
        if not snap.get("perception"):
            return frames
        from .working_memory import select_for_model
        labels = [select_for_model(None,snap,None,x["source"],{}) for x in frames]
        self.select(snap,labels,frames)
        chosen = snap.get("focus")
        if not chosen or snap["images"]:
            return frames
        chosen["prepared"] = True
        detail = snap.get("detail")
        key = chosen["key"]
        follow = self.interests.selected
        if follow and not any("pixels/"+f["view"]==follow["key"] for f in frames):
            self.interests.miss()
        if key.startswith("pixels/") and detail and detail.get("sites"):
            i = chosen["material"]["图号"]-1
            if frames[i].get("area"):
                chosen["material"]["图号"] = 1
                chosen["isolated"] = True
                chosen["pursued"] = "前次留下_仍未验证" in chosen["material"]
                if chosen["pursued"]:
                    chosen["decision"] = "inquiry/1"
                if chosen["pursued"] and follow:
                    chosen.update(follows=follow["key"],relevance=follow["relevance"],
                                  shared_terms=follow["overlap"])
                    if follow.get("goal_ref"):
                        chosen["goal_ref"] = follow["goal_ref"]
                        snap["default_refs"] = list(dict.fromkeys([
                            follow["goal_ref"],follow["uid"],
                            *([follow["progress_ref"]] if follow.get("progress_ref") else []),
                            *snap["default_refs"]]))[:12]
                if chosen["pursued"] and snap.get("panorama"):
                    same = next((item for item in frames if item.get("context")
                               and item["source"]==frames[i]["source"]),None)
                    if same:
                        chosen["surround"] = True
                        return [frames[i],same]
                snap.pop("panorama",None)
                return [frames[i]]
        if key.startswith("av:") and "visual" not in snap["trigger"]["kinds"]:
            chosen["isolated"] = True
            snap.pop("detail",None)
            snap.pop("panorama",None)
            return []
        return frames


def backdrop(snap,body,activity):
    """Present less repeated context without erasing it from the snapshot."""
    focus = snap.get("focus")
    if not focus:
        return body,activity,{}
    if activity and activity.get("当前") and not focus["key"].startswith("thought/"):
        current = {k:v for k,v in activity["当前"].items() if k in
                   ("编号","状态","原目标","自己留下的承诺","可打断","版本")}
        activity = {"当前":current}
    soft = {"本机设备","上次实际决策设备","当前服务","决策开销","实测主机",
            "上次决定实际引用的资料","最近推理服务变化","自己看过的同一位置","上个已处理快照后",
            "单轮加速服务已连接","剩余推理秒","引起注意的观察"}
    current = {k:v for k,v in body.items() if k not in soft}
    if focus.get("isolated"):
        # Keep previous intentions and unverified associations out of a
        # narrow reading unless they are the chosen subject. They are still
        # preserved, addressable and can compete with the next observation.
        current.pop("视觉外观估计_非读字结果",None)
        current.pop("全景依据",None)
        if activity and activity.get("当前"):
            activity = dict(当前={k:v for k,v in activity["当前"].items()
                                   if k in ("编号","版本","状态","可打断")})
        current["当前视野"] = ("这一轮集中在附图的局部，四周暂未展开。" if focus["key"].startswith("pixels/")
                             else "这一轮注意声音，没有附图。")
    old = current.get("旧经历线索_不是当下事实")
    if old and focus.get("isolated") and focus.get("ref")!=old.get("当前依据"):
        current["旧经历线索_不是当下事实"] = {k:v for k,v in old.items()
                               if k in ("记录","距当时秒","状态","活动现状","当前依据")}
    elif old and old.get("记录") and focus.get("ref")!=old.get("记录"):
        facts = old.get("当时写下") or {}
        current["旧经历线索_不是当下事实"] = {
            **{k:v for k,v in old.items() if k in ("记录","原依据仍有效","距当时秒","相似分数",
                "状态","当前依据","旧依据","通道数","非概率","后续记录","活动现状","记录晚于快照秒")},
            "当时写下":{k:a.clean(v,96) for k,v in facts.items() if k in ("finding","question")}}
    overview = current.get("持续观察")
    if overview:
        current["持续观察"] = {k:overview[k] for k in ("视野像素","距今秒","视觉覆盖","音频覆盖","中断")
                             if k in overview}
    if snap.get("trigger",{}).get("kinds") and "service" in snap["trigger"]["kinds"]:
        current["最近推理服务变化"] = body.get("最近推理服务变化")
    if focus["key"].startswith("pixels/"):
        current["注意范围"] = "同一块内容可能在不同分辨率下可辨程度不同，具体字样须有清晰的局部依据。"
    foreground = dict(浮现的来源=focus["origin"],内容=focus["material"])
    if focus["recurrence"]>1.5:
        foreground["近期情况"] = "几次思路相似。旧说法本身不增加证据。"
    return current,activity,foreground
