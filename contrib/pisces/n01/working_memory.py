"""Construct a versioned working set from the ordinary history, never a ranked action menu."""
import json
from collections import Counter
import re
import time

from . import accelerator,activities as a,av_coverage,episodes,operations,physiology,reappraisal,sensory,visual_memory,witnesses
from .conjecture import canonical
from .trajectory import stamp


class Associations:
    """Readout of past perspectives evoked by the current encoded field.

    The ledger, including empty turns, remains authoritative. A visual
    match can bring an old interpretation to mind but cannot confirm it.
    No candidates for action, ranking or next-tool decisions live here.
    """
    def __init__(self):
        self.bound = {}
        self.matches = {}
        self.last = None

    def presented(self,turn,codes):
        self.bound[turn] = tuple(codes)

    def accept(self,uid,row):
        views = self.bound.pop(row["turn"],())
        self.last = row["turn"]
        if not any(row["request"].get(k) for k in ("finding","question","idea","goal")):
            return
        for code in views:
            self.matches[code] = uid

    def recall(self,log,work):
        active = []
        snap = work.snapshot
        h,now = log.history,snap["when"]
        used = set()
        for code in work.codes:
            earlier = self.matches.get(code)
            if not earlier or earlier in used or not h.available(earlier,now):
                continue
            past = log.read(earlier)
            if past["turn"]==self.last or any(not h.available(i,now) for i in past["refs"]):
                continue
            claim = past["request"]
            memo = claim.get("question") or claim.get("finding") or claim.get("idea") or claim.get("goal")
            ref = select_for_model(log,snap,None,earlier,None)["ref"]
            index = work.codes.index(code)
            used.add(earlier)
            active.append(dict(本次画面=work.labels[index]["ref"],过去的想法=ref,
                               距今秒=round((now-past["produced"])/1e6,1),
                               当时的疑问或判断=a.clean(memo,96)))
        if active:
            snap["data"]["同一视觉编码唤起的往事_不保证仍成立"] = active


def visible(h,at,limit=4):
    result = []
    for item in reversed(h.events):
        if item.speaker!=witnesses.VERSION or not h.available(item.uid,at):
            continue
        value = json.loads(item.content)["event"]
        if value["at"]*1000000>at or value.get("value",{}).get("withdrawn"):
            continue
        result.append(item)
        if len(result)==limit:
            break
    return result


def report(event,name,limit):
    """Render a single current edition without turning it into a standing instruction."""
    rec = json.loads(event.content)["event"]
    original = rec["value"]
    text = original.get("text") if rec["kind"]=="note" else None
    return [name(event.uid),dict(来源=rec["source"],版本=rec["version"],
            UTC=time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime(rec["at"])),
            内容=a.clean(text if isinstance(text,str) else canonical(original),limit))]


def sensor(log,eye):
    c = eye.last_condition
    if not c:
        return None
    i = log.read(c["uid"])
    v,f = i["visual"],i["summary"]
    fine = f["fine"]
    counts = fine["counts"]
    stamp_s = log.history.read(c["uid"]).happened/1e6
    return dict(历史输入=i["recorded"],视野像素=eye.last["shape"],画面时刻=stamp_s,
                距今秒=round(time.time()-stamp_s,2),跨帧预测在先=v.get("live",False),
                视觉覆盖=f["visual_covered"],音频覆盖=f.get("audio_covered"),声学活动片数=f["active"],
                音色概况=f["texture"],中断=v["gap"],观察帧=f["frames"],变化包=counts["changed"],
                合并范围=[fine["first"],fine["last"]],缺口秒=f["gap"],
                细节范围=[p["rect"] for p in c["focus"][-1:]],
                当前资源压力=[n["basis"] for n in c.get("needs",[]) if n["kind"]=="regulation"],
                覆盖问题=[n["basis"] for n in c.get("needs",[]) if n["kind"]=="maintenance"])


def interval(h,state,at,eye):
    """Describe deliveries, separately from the model's reason for waiting.

    Use the individual sample clock and report coverage. A low-rate batch
    can straddle the wait. Silence in a channel never establishes absence.
    """
    if not state or not state.get("watch"):
        return None
    bound = state["watch"]["bound"]
    first = state["updated"]
    direct = 0
    for event in h.events[h.positions[bound]+1:]:
        if event.happened<first or event.happened>at:
            continue
        if event.speaker==witnesses.VERSION and h.available(event.uid,at):
            direct += int(bool(operations.readable(event)))
    return dict(已过秒=round((at-first)/1e6,2),直接送入资料=direct,
                实际采样=eye.sampled_since(first,at),范围="只计已收最近256包中的该时段，像素变化不直接说明含义")


def revisit(brain,earlier,now,name):
    """Recall the area the model examined, if it is still observed.

    The readout describes a previously chosen crop, regardless of what
    happens to be depicted there. No new camera requests are made.
    """
    if not brain.pending_image:
        return None,[]
    receipt = brain.log.read(brain.pending_image)
    if now-receipt["arrived"]>90_000_000 and brain.pending_image!=brain.latest:
        return None,[]
    rect = receipt["result"].get("box")
    if receipt["tool"]!="look" or not rect:
        return None,[]
    regions = [q for (_,box),q in brain.eye.regions.items() if box==tuple(rect)]
    if not regions:
        return None,[]
    history = max(regions,key=lambda q:q[-1][1]["when"])
    latest,point = history[-1]
    if point["when"]*1e6<=receipt["arrived"] or point["when"]*1e6>now:
        return None,[]
    row = dict(此前主动查看=name(brain.pending_image),原图范围=rect,
               最近变化=name(latest),距今秒=round(now/1e6-point["when"],2))
    previous = list(history)[-2:-1]
    if previous:
        old,origin = previous[0]
        row.update(前次变化=name(old),间隔秒=round(point["when"]-origin["when"],2),
                   两幅局部原像素相同=point["key"]==origin["key"])
    timing = brain.log.read(latest)["uid"]
    selected = brain.log.read(timing)["summary"]["fine"].get("focus")
    if selected and selected.get("forecast"):
        row["根据往次间隔估计再变秒数"] = selected["forecast"]["after_s"]
    fresh = point["when"]*1e6>earlier
    row["晚于上次工作快照"] = fresh
    return row,([latest]+[i for i,_ in previous] if fresh else [])


def previous_evidence(log,previous):
    sources = Counter()
    for uid in previous["refs"]:
        item = log.history.read(uid)
        if not item:
            continue
        kind = item.speaker
        if kind==a.REPORT:
            r = log.read(uid)
            kind = r["tool"]+(" 操作画面" if r.get("picture") else " 操作回执，无图")
        elif kind==sensory.VERSION:
            kind = "全景观察"
        elif kind=="sensory-inference/1":
            kind = "局部观察"
        sources[kind] += 1
    return dict(sources)


def origin(log,uid,now,name):
    """What did the author actually cite? Never assign a speaker in an image."""
    h = log.history
    node = h.read(uid) if uid else None
    if not node or node.speaker not in (a.INNER,a.ACTOR):
        return None
    body = log.read(uid)
    valid = all(h.available(k,now) for k in (uid,*body["refs"]))
    channels = Counter()
    for ref in body["refs"]:
        item = h.read(ref)
        if not item:
            channels["失去依据"] += 1
            continue
        group = item.speaker
        if group in (a.INNER,a.ACTOR,a.MEMORY):
            label = "自身记录"
        elif group==a.REPORT:
            decision = log.read(ref)
            label = "操作回执含画面" if decision.get("picture") else "操作回执"
        elif group==witnesses.VERSION:
            label = "外部递交的记录"
        elif group in (sensory.VERSION,"sensory-inference/1","perception/1"):
            label = "视听采样"
        else:
            label = "其他记录"
        channels[label] += 1
    return dict(当时记录=name(uid),距今秒=round((now-body["produced"])/1e6,1),
                原依据仍有效=valid,自己显式引用=bool(body["request"].get("refs")),
                关联的来源种类和数目=dict(channels))


def authorship(log,activities,now,name):
    """Use the actual formulation, not the later revision of the activity."""
    fields = activities.authored.get(activities.current,{})
    by = {}
    for k,label in (("goal","目标"),("question","问题"),("commitment","承诺"),("next","打算")):
        if fields.get(k):
            by.setdefault(fields[k],[]).append(label)
    return [dict(row,写下的内容=labels) for uid,labels in by.items()
            if (row:=origin(log,uid,now,name))]


def snapshot(brain,triggers):
    log,h = brain.log,brain.log.history
    now = stamp()
    state = brain.activities.get()
    tools = list(brain.slot.tools)
    coverage = (av_coverage.current(brain.eye,brain.percepts,now)
                if brain.input_mode=="attached" else None)
    data = dict(身份=brain.identity["mission"],环境=brain.identity["environment"],
                此次进入工作集=triggers["kinds"],UTC=time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime()),
                当前活动_你先前的打算=brain.activities.compact(),实测主机=episodes.readings(physiology.resources(brain.root)),
                本机设备=brain.device,单轮加速服务已连接=brain.accelerated,
                本次进程推理秒上限余量=round(max(0.,brain.budget-brain.wall),2),
                决策开销=episodes.expense(brain.computations),当前服务=brain.service,
                持续观察=sensor(log,brain.eye),采集=brain.input_mode,
                最近画面及时=coverage["live"] if coverage else None)
    if brain.accelerated:
        meter = accelerator.allocation(getattr(brain.channel,"endpoint",None),now)
        if meter is not None:
            data["加速租期与拨款"] = meter
    if brain.identity.get("established"):
        data["初始说明时间UTC"] = time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime(
            brain.identity["established"]/1e6))
    refs = {}
    fallback = []
    images = []
    if state:
        from .reappraisal import retained
        authors = brain.activities.authored.get(state["id"],{})
        for field,label in (("idea","假说"),("finding","旧判断_非本次证据")):
            if authors.get(field) and not retained(h,authors[field],field,now):
                data["当前活动_你先前的打算"]["当前"].pop(label,None)
    if "mouse" in tools:
        data["实际操作范围"] = ("专用屏幕可以移动指针，在桌面、文件管理器、文本窗口可点击和滚动。"
                            "其他界面滚动取决于设备许可。无键盘或发送权限。以实际回执核对效果。")
        if "keys" in tools:
            data["实际操作范围"] = ("这台电脑归你使用。桌面、文件管理器和文本编辑器可点击、滚动和导航，"
                "在编辑器打字或查找文字，可保存自己的笔记。其他窗口只可按许可移动、滚动或切换。"
                "操作效果以实测为准。")
        if brain.pointer_uncertain:
            data["尚需核实"] = "先前输入结果未知，应先重新看屏幕"
    def name(uid):
        for label,key in refs.items():
            if key==uid:
                return label
        label = "e"+str(len(refs)+1)
        refs[label] = uid
        return label

    from .av_consequence import foreground,position,measured_pointer
    from .pointer import MOTOR
    motor = {}
    last_event = log.read(brain.latest) if brain.latest else {}
    ongoing = (last_event.get("result") or {}).get("feedback")=="stream/1"
    window = foreground(log,brain.eye,brain.latest,now,name)
    if window:
        data["前台窗口实测"] = window
    if "mouse" in tools:
        cursor = position(log,brain.results,now,name,getattr(brain.eye,"pointer",None))
        if "keys" in tools:
            motor["motor"] = MOTOR
            pose = measured_pointer(log,brain.eye,brain.latest,now)
            if pose:
                motor["pose"] = pose
                data["自身指针"] = dict(最近实测指针=pose["point"],当时屏幕宽高=pose["shape"],
                    距实测秒=round(now/1e6-pose["sampled"],3),依据=name(pose["ref"]),来源=pose["source"])
            else:
                data["自身指针"] = dict(当前位置="未知，未取得新的指针实测")
            if ongoing:
                from .desktop_input import path
                observed = path(last_event["result"].get("sequence") or {})
                if observed and h.positions[brain.latest]>=brain.through:
                    data["自身指针"]["移动实测_动作横纵像素"] = observed
            elif cursor and "我上次操作鼠标的回执" in cursor:
                data["自身指针"]["我上次操作鼠标的回执"] = cursor["我上次操作鼠标的回执"]
        elif cursor:
            data["自身指针"] = cursor
    perception = None
    if getattr(brain,"percepts",None) is not None:
        from .av_recall import present
        from .av_consequence import restrictions
        current_senses,perception = present(brain,now,name)
        data.update(current_senses)
        if state:
            previous_authors = authorship(log,brain.activities,now,name)
            if previous_authors:
                data["我自己写下的活动来源"] = previous_authors
        if perception and "mouse" in tools:
            failed = restrictions(log,brain.results,now,name)
            if failed:
                data["以往未能执行的鼠标操作"] = failed
    if "listen" in tools and not any(data.get(k) for k in
            ("回环里听见的话_身份与内容未核实","系统回环_混合声道")):
        tools.remove("listen")
    if brain.eye.last_condition:
        ref = brain.eye.last_condition["uid"]
        data["全景依据"] = name(ref)
    elif log.base:
        data["承接已有经历"] = dict(记录段=log.base["previous_observations"],
                        来源="此前观察进程，未决末帧结果未知",最后时间=log.base["final_time"])
    current = []
    changes = []
    cues = []
    for ref in triggers["refs"]:
        event = h.available(ref,now)
        if not event:
            continue
        if event.speaker==witnesses.VERSION:
            material = operations.readable(event)
            if material:
                current.append(report(event,name,500))
                fallback.append(ref)
        if event.speaker==sensory.VERSION:
            value = log.read(ref)
            f = value["summary"]
            loc = f["fine"].get("focus") or {}
            point = log.read("situation:"+ref)
            cue = dict(依据=name(ref),距今秒=round((now-event.happened)/1e6,2),
                       视觉情况=f["fine"]["reasons"],有声片段=f["active"])
            if f["active"]:
                cue["声纹特征"] = f["texture"]
            if point["focus"]:
                frame = "situation:"+ref
                if not value["recorded"] and f["fine"]["counts"]["novel"]:
                    cues.append(frame)
                cue.update(局部依据=name(frame),局部范围=point["focus"][-1]["rect"],
                           该位置出现次数=loc.get("seen"),按时出现=loc.get("expected"))
                if loc.get("forecast"):
                    cue["估计下次间隔秒"] = loc["forecast"]["after_s"]
            changes.append(cue)
    if changes:
        data["引起注意的观察"] = changes
    if current:
        data["新收到的外部资料"] = current
    if getattr(brain,"order",None):
        effect = brain.order
        data["在途操作"] = dict(自己的提案=name(effect["proposal"]),活动=effect["activity"],
                             工具=effect["tool"],阶段=effect["kind"])
    receipt = None
    if brain.latest and not ongoing and last_event["tool"] not in a.REST:
        receipt = last_event
        answer = receipt["result"]
        last = dict(编号=name(brain.latest),操作=receipt["tool"],结果=receipt["status"],
                    距今秒=round((now-receipt["arrived"])/1e6,2))
        last.update(receipt_facts(log,receipt,now,name))
        if receipt["tool"]=="look":
            last["作用"] = "请求拍照，没有移动或按下鼠标"
        if receipt["tool"]=="mouse":
            last["请求的动作"] = log.read(receipt["order"])["request"]["args"].get("action")
        if receipt["tool"]=="find":
            last["返回"] = [dict(ref=name(item["ref"]),source=item["source"],text=a.clean(item["text"],260))
                            for item in answer.get("matches",[]) if h.available(item["ref"],now)]
        elif receipt["tool"]=="measure" and "readings" in answer:
            last["返回"] = dict(UTC=answer["utc"],资源=episodes.summary(receipt))
        else:
            last["返回"] = a.clean(canonical(answer),1500)
        if receipt.get("picture") and h.positions[brain.latest]>=brain.through:
            images.append(brain.latest)
            last["画面像素"] = receipt["picture"]["shape"]
        elif h.positions[brain.latest]<brain.through:
            last["已经看过"] = True
        data["最近实际回执"] = last
    if state and state.get("proposal"):
        previous = log.read(state["proposal"])
        start = log.read(previous["turn"])["at"]
        data["上次决定实际引用的资料"] = previous_evidence(log,previous)
        if previous["request"].get("tool") and previous["request"]["tool"] not in a.REST:
            data["最近请求"] = dict(tool=previous["request"]["tool"],
                                      args=a.clean(canonical(previous["request"]["args"]),240))
        if not images and brain.eye.last_condition:
            details,updates = revisit(brain,start,now,name)
            if details:
                data["自己看过的同一位置"] = details
                cues = list(dict.fromkeys([*cues,*updates]))
    if state and state.get("watch"):
        data["等待以来"] = interval(h,state,now,brain.eye)
    if brain.latest and not ongoing and last_event["tool"] not in a.REST:
        data.update(episodes.recent(log,brain.results,name,now))
    if brain.through and brain.eye.last_condition:
        window = h.events[brain.through-1]
        data["上个已处理快照后"] = brain.eye.sampled_since(window.happened,now)
    notes = []
    for uid in reversed(brain.writings):
        if not h.available(uid,now):
            continue
        item = log.read(uid)
        notes.append([name(uid),a.clean(item["title"],90),a.clean(item["text"],220)])
        if len(notes)>=3:
            break
    if notes:
        data["自己的暂定笔记"] = notes
    if not current:
        prior = visible(h,now,2)
        if prior:
            data["可见外部记录"] = [report(i,name,260) for i in prior]
    if brain.problem:
        data["上次未执行的原因"] = brain.problem
    if brain.last_plan_device:
        data["上次实际决策设备"] = brain.last_plan_device
    focus = None
    if getattr(brain,"profile",None) and "keys" in tools:
        data["实际操作范围"] = ("仅限专用隔离桌面已授权的程序和操作。输入确认与程序结果分别核实。"
                                  "目标或输入点不明确时先看新画面。")
        if brain.latest:
            latest = log.read(brain.latest)
            focus = latest["result"].get("focus")
            if focus and not ongoing:
                data["最近一次输入位置"] = dict(依据=name(brain.latest),位置=focus,
                            距今秒=round(now/1e6-focus["observed"],2),范围="当时采样，执行时会复核")
            progress = latest["result"].get("sequence")
            if progress and not ongoing:
                data["输入进度"] = {k:progress[k] for k in ("confirmed","unknown","unsent","reason",
                                            "lifecycle","application","goal")}
    if brain.service_transition:
        change = brain.service_transition
        data["最近推理服务变化"] = dict(距今秒=round((now-change["at"])/1e6,1),
                                         加速已接入=change["attached"],本地可继续=change["local"])
    if brain.eye.last_condition:
        fallback.append(brain.eye.last_condition["uid"])
    if brain.latest and (not perception or log.read(brain.latest)["tool"] not in a.REST):
        fallback.append(brain.latest)
    if not fallback:
        fallback.append("self:mission")
    thread = None
    if (perception and receipt and h.positions[brain.latest]>=brain.through
            and not current and receipt["tool"] in ("look","mouse","keys","inspect","listen")):
        thread = retain_question(brain,receipt,name)
    task = state["id"] if state else None
    from .regulation import reading
    grounding = reading(brain.eye.last_condition,data,name) if perception else None
    effort = getattr(brain,"effort",None)
    investment = effort.reading(log,task) if effort else None
    return dict(model=brain.revision,visual=brain.world_revision,history=h.version,when=now,
                desktop_input="keys" in tools,**motor,
                investment=investment,
                control=brain.control_version,scope=brain.slot.scope,activity=task,
                version=state["revision"] if state else None,refs=refs,tools=tools,data=data,
                default_refs=fallback[:10],images=images,trigger=triggers,perception=perception,
                coverage=coverage,grounding=grounding,
                last=brain.latest,cues=cues,mode=brain.input_mode,state=log.session.owner.status()["state"],
                investigating=thread,**({"focus":focus} if focus else {}))


def retain_question(brain,receipt,name):
    """Bring the origin of this particular inspection to its real result."""
    from .trajectory import materialize
    proposal = brain.log.read(receipt["order"])
    event = brain.experiences.episodes.get(proposal["turn"])
    if not event:
        return None
    old = json.loads(materialize(brain.db,event["request"]))["context"]
    focused = old.get("focus") or {}
    if focused.get("decision"):
        subject = focused["material"]
        topic = dict(我之前写下的内容=subject["前次留下_仍未验证"],
                   来源类别=subject.get("我当时写的是","此前自己的记录"),早先范围=subject["范围"],
                   早先位置=subject.get("局部形状的屏幕中心坐标"),起点=event["turn"],
                   初次视野=old["detail"]["ref"],次数=0)
        source = old["refs"].get(subject.get("上次自己写下的记录"))
        if source:
            topic["作者记录"] = source
        if subject.get("我自己提出的目标"):
            topic["自己提出的目标"] = subject["我自己提出的目标"]
    elif old.get("investigating"):
        topic = dict(old["investigating"])
    elif old.get("detail") and (old["detail"]["ref"] in proposal["refs"]
            or (old.get("aim") or {}).get("source")==old["detail"]["ref"]):
        region = old["detail"]
        topic = dict(早先范围=region["rect"],早先位置=region.get("sites"),
                    起点=event["turn"],初次视野=region["ref"],次数=0,
                    作者记录=receipt["order"],来源类别="实际提案")
    else:
        return None
    topic.pop("所看局部像素核对",None)
    if "原观察" in topic:
        topic["我之前写下的内容"] = topic.pop("原观察")
        topic["来源类别"] = "此前自己的记录"
    if topic.get("作者记录"):
        topic["原记录依据"] = name(topic["作者记录"])
    topic.update(次数=topic["次数"]+1,回执=name(brain.latest),上次操作=receipt["tool"],
                 上次参数=proposal["request"].get("args",{}),
                 原因=a.clean(proposal["request"].get("why",""),128),
                 预期=a.clean(proposal["request"].get("expect",""),150))
    return topic


def receipt_facts(log,receipt,now,name):
    """Request, execution interval, result and net measurements are distinct."""
    proposal = log.read(receipt["order"])
    result = receipt["result"]
    facts = dict(发起者="自己",请求=name(receipt["order"]),原活动=proposal.get("activity"),
        请求距今秒=round((now-proposal["produced"])/1e6,3),
        执行端=receipt.get("source"),收到距今秒=round((now-receipt["arrived"])/1e6,3))
    if receipt.get("actual_start") and receipt.get("actual_end"):
        facts["执行起止距今秒"] = [round((now-receipt[k])/1e6,3)
                                 for k in ("actual_start","actual_end")]
    else:
        facts["执行起止距今秒"] = None
    if isinstance(result,dict):
        measured = {k:result[k] for k in ("cursor","earlier_cursor","button_cycles",
                    "action","placed","box","observed","cursor_sampled","events") if k in result}
        if measured:
            facts["设备报告"] = measured
        before,after = (result.get(k) for k in ("earlier_cursor","cursor"))
        if all(type(p)==list and len(p)==2 and all(type(x)==int for x in p)
               for p in (before,after)):
            facts["指针实测净位移"] = [b-a for a,b in zip(before,after)]
        from . import desktop_input
        path = desktop_input.path(result.get("sequence") or {})
        if path:
            facts["逐步指针实测_动作横纵像素"] = path
    return facts


def common(snap,codes):
    """Unabridged source boundaries shared by all modes, including repair."""
    data = snap["data"]
    activity = (data.get("当前活动_你先前的打算") or {}).get("当前") or {}
    current = {k:activity[k] for k in ("编号","名称","版本","状态","原目标","未决","自己留下的承诺",
               "原打算","继续条件","暂缓或结束理由","唤醒约定") if k in activity}
    authors = [dict(编号=x["当时记录"],自己写下=x["写下的内容"],依据有效=x["原依据仍有效"],
                    距今秒=x.get("距今秒"))
               for x in data.get("我自己写下的活动来源",())]
    prior = data.get("最近实际回执") or {}
    receipt = {k:v for k,v in prior.items() if k not in ("返回","已经看过")}
    survey = data.get("持续观察") or {}
    fields = ("视野像素","距今秒","视觉覆盖","音频覆盖","中断","缺口秒","当前资源压力")
    common = dict(自己先前的活动=current or None,作者记录=authors,
        最近实际回执=receipt or None,在途未结算=data.get("在途操作"),
        状态与实测=(snap.get("grounding") or {}).get("visible") or
              dict(状态="预测缺测",资源=data.get("实测主机")),
        观察范围={k:survey[k] for k in fields if k in survey} or None,
        实际操作范围=data.get("实际操作范围","只限下面列出的工具"),
        附图=[{k:v for k,v in label.get("description",{}).items()
               if k in ("来源","原图范围","距本次快照秒","实拍指针热点","指针图层")}
              | dict(图=i,依据=label["ref"]) for i,label in enumerate(codes,1)])
    if snap.get("motor") and not receipt:
        common.pop("最近实际回执",None)
    if data.get("加速租期与拨款"):
        common["加速租期与拨款"] = data["加速租期与拨款"]
    if snap.get("investment"):
        common["本活动实测投入_不含其他活动"] = snap["investment"]
    if snap.get("meaning"):
        guess = snap["meaning"]
        common["内容预测_非实测"] = dict(
            条件=guess["tool"] or "期间无操作时的下一幅全景",
            依据距快照秒=round(guess["age"],2),
            与已见画面的表示距离=round(guess["distance"],4),
            历史样本分散度=round(guess["spread"],4),
            口径="按训练方差归一的平方距离，不能当作概率或操作成功",
            状态="试用" if guess["grade"]=="trial" else "已发布")
        if guess.get("unseen_action"):
            common["内容预测_非实测"]["训练覆盖"] = "训练时未见此类输入"
        facts = guess.get("consequences")
        if facts:
            consequences = dict(可比段数=facts["available"],同类经历的前后距离估计=round(facts["variation"],4),
                                范围="距离不代表学到了东西，时间仅限带图且确认的操作")
            if "time" in facts:
                consequences.update(若确认的发起至回执秒=round(facts["time"][0],3),
                                     其中设备秒=round(facts["time"][1],3),有计时的段数=facts["timed"])
            if "passive" in facts:
                consequences.update(不操作时与当前的预计距离=round(facts["passive"],4),
                                    两种预期之间的距离=round(facts["contrast"],4))
            common["内容预测_非实测"].update(consequences)
        if snap.get("analogues"):
            common["相似经历_不同于眼前实况"] = snap["analogues"]
        if snap.get("comparison"):
            previous = snap["comparison"]
            common["最近内容预测的实测误差"] = dict(
                条件=previous["tool"] or "期间无操作",归一平方误差=round(previous["distance"],4))
            score = previous.get("comparison")
            if score:
                meter = common["最近内容预测的实测误差"]
                meter["假设画面保持时的误差"] = round(score["current"],6)
                if "recent16" in score:
                    meter["同类最近至多16次均值的误差"] = round(score["recent16"],6)
                meter["检索检验"] = "只改变预测时可检索的经历。去掉后误差增加，表示该组有助于这次预测，不证明行动有收益。"
            if previous.get("expected") and previous.get("actual"):
                common["最近内容预测的实测误差"].update(
                    当时预计回执秒=round(previous["expected"][0],3),实测回执秒=round(previous["actual"][0],3))
    if snap.get("directed"):
        common["先前主动关注"] = snap["directed"]
    index = reappraisal.excerpts(snap)
    if snap.get("evoked"):
        passages = {}
        for label,item in snap["evoked"].items():
            row = dict(item)
            if "当时原文节选" in row:
                row["当时原文节选"] = {k:reappraisal.quote(index,v)
                                   for k,v in row["当时原文节选"].items()}
            passages[label] = row
        common["往事候选_相似不等于同一对象"] = passages
    if snap.get("theories"):
        common["暂定解释_可修订"] = {k:{**node,"内容":{"idea":reappraisal.quote(index,node["内容"]["idea"])}}
                        if node["类型"]=="idea" else node for k,node in snap["theories"].items()}
    if snap.get("source_links"):
        common["回忆与解释所引的同一记录_限本轮可见"] = snap["source_links"]
    if snap.get("contested"):
        common["版本提示"] = "部分训练材料已修订，熟悉感不能作为其当前依据"
    if data.get("原意向"):
        common["未执行_可重新提案"] = data["原意向"]
    if snap.get("prospect"):
        item = snap["prospect"]["forecast"]
        common["意向条件预测_非实测"] = (dict(动作=item["request"],
            历史同种工具实测数=item["support"],设备确认概率=round(item["device"],4),
            用时秒估计=round(item["delay"],2),目标及归因="未知",
            范围="未校准，样本少时可能失准") if item else None)
    if data.get("尚需核实"):
        common["尚需核实"] = data["尚需核实"]
    if data.get("新收到的外部资料"):
        common["收到的外部报告_内容待核"] = data["新收到的外部资料"]
    elif data.get("可见外部记录"):
        common["已收到的外部报告_当前有效版本"] = data["可见外部记录"]
    if snap.get("action_history"):
        common["相同局部的历史后果_不证因果"] = snap["action_history"]
    return common


def prompt(snap,codes,*,compact=False):
    # Select the foreground independently, then join at the actual model
    # boundary. No branch can rewrite or discard the shared evidence.
    snap["figure_refs"] = a.figures(codes)
    snap["quotation_format"] = "references/1"
    shared = common(snap,codes)
    snap["common"] = shared
    if compact:
        # Keep the same current readings, sources, tools, proposed input and
        # revisions. Only historical, duplicate statistics are displaced.
        shared = dict(shared)
        for key in ("相同局部的历史后果_不证因果","最近内容预测的实测误差"):
            shared.pop(key,None)
    foreground = focus_prompt(snap,codes,compact=compact)
    if 'theories' in snap and not snap.get("implicit"):
        from .theory_graph import GUIDE
        foreground += '\n'+GUIDE
    if snap.get("middle"):
        if not snap.get("implicit"):
            from .knowledge import GUIDE
            foreground += "\n"+GUIDE
        if snap.get("knowledge"):
            foreground += "\n可修订命题 "+canonical(snap["knowledge"])
        if not snap.get("implicit") and any(snap["data"].get(k) for k in ("回环里听见的话_身份与内容未核实","系统回环_混合声道")):
            foreground += "\n单独用 attend 指向听觉依据，可在原声缓冲仍有效时复听该段。"
        if not snap.get("implicit"):
            foreground += ("\n可选 uptake 用本轮新增依据编号标记采用 adopted、存疑 contested、"
                           "暂缓 deferred 或无关 irrelevant。没有标记时只登记接触。")
    if snap.get("confirmation") and not snap.get("implicit"):
        foreground += ('\n原输入还没执行。你可结合预测改变打算。若仍要原样执行，可用 {"input":"<confirm>"}。'
                       "")
    elif snap.get("prospect") and not snap.get("desktop_input"):
        foreground += ("\n原意向还没有执行。参考预测和现有证据重新决定。"
                       "若维持或修改，写完整 tool、args。也可仅更新认识或用 {} 暂缓。")
    return ("当时可知的公共依据，空缺为未知。自己的说法是历史判断。\n"+
            canonical(shared)+reappraisal.reminder(snap)+"\n"+foreground).replace("<|","＜｜")


def focus_prompt(snap,codes,*,compact=False):
    body = dict(snap["data"])
    for key in ("我自己写下的活动来源","在途操作","新收到的外部资料","实测主机","实际操作范围"):
        body.pop(key,None)
    activity = body.pop("当前活动_你先前的打算",None)
    for key in ("可见外部记录","加速租期与拨款"):
        body.pop(key,None)
    mission = canonical(dict(初始身份与职责说明原文=body.pop("身份"),
            记录时间UTC=body.pop("初始说明时间UTC",None)))
    updates = {k:body.pop(k) for k in
               ("事前预期_仍需比对","最近实际回执","连续相同请求实况","等待以来",
                "自己看过的同一位置","上次未执行的原因") if k in body}
    if codes:
        body["所附画面顺序"] = codes
    if activity:
        body["其他活动"] = activity.get("其他",[])
        current = activity.get("当前") or {}
        index = reappraisal.excerpts(snap)
        body["本活动的未核实内容"] = {k:reappraisal.quote(index,v) for k,v in current.items()
                              if k in ("旧判断_非本次证据","假说","备选解释")}
    # The protocol and public evidence are identical across scenes. These
    # fields are temporal registrations, not a privileged response strategy.
    if compact:
        for key in ("其他活动","上次实际决策设备","以往未能执行的鼠标操作","决策开销",
                    "自身指针_历史位置","上次工具","当前服务","原意向","持续观察"):
            body.pop(key,None)
        for key in ("最近实际回执","连续相同请求实况","自己看过的同一位置"):
            updates.pop(key,None)
    if snap.get("overlap"):
        body["先前与本次实拍"] = juxtapose(snap,body,codes,"")
    if snap.get("investigating"):
        body["先前请求与当前结果"] = {k:v for k,v in snap["investigating"].items()
                          if k not in ("起点","初次视野","作者记录")}
    stream = snap.get("desktop_input")
    if snap.get("implicit"):
        # Current controls are appended once, after all recalled material.
        instructions = ""
    elif stream:
        from . import desktop_input
        instructions = desktop_input.instructions(snap)
    else:
        instructions = "\n".join(a.signature(name) for name in snap["tools"])
    if snap.get("coverage"):
        warning = av_coverage.describe(snap["coverage"],"coverage" in snap["trigger"]["kinds"])
        if warning:
            instructions += ("\n本次快照时的采样情况 "+canonical(warning)+
                         "。未取得新样本的时间里，无法判断画面是否静止、电脑是否无声。")
    if snap.get("aim"):
        aimed = snap["aim"]
        instructions += ("\n图"+str(aimed["image"])+"中各个形状可以直接指向。图内位置从左上角算起。"
             +("点名只在本轮有效。" if stream else "使用 mouse 时可用 point 代替 x、y，只在本轮有效。")
             +canonical(aimed["points"]))
        if body.get("自身指针"):
            instructions += "\n最近一次实测，指针可能已移动。"+canonical(body["自身指针"])
    text = "\n".join([mission,"本次经历与记忆",canonical(body),
                      "最新证据",canonical(updates),"" if snap.get("implicit") else "可用能力",instructions,
                      "原图范围依次为屏幕左、上、宽、高。旧画面没有当前操作权限。",
                      "" if snap.get("implicit") else a.INPUT_PROTOCOL if stream else a.PROTOCOL,
                      "先前的打算由你拟定，可以修改、暂缓或结束。结合实测余量、已付成本和未决问题，"
                      "权衡功能维持、承诺与学习。若有值得区分的解释，可自己决定如何查证。"
                      "没有值得做的事可以留空。"])
    # Escape reserved tokenizer sentinels anywhere in quoted material.
    return text.replace("<|","＜｜")


def juxtapose(snap,body,codes,instructions):
    match = snap["overlap"]
    snap["figure_refs"] = a.figures(codes)
    locator = snap.get("locator") or {}
    if (len(codes)==3 and locator.get("map") and locator["figure"]==3 and
            snap["refs"][codes[2]["ref"]]==locator["source"]):
        codes = codes[:2]
    if len(codes)!=2 or [snap["refs"][code["ref"]] for code in codes]!=[
            match["old"],match["current"]]:
        raise ValueError("unbound comparison")
    now = snap["when"]/1.e6
    facts = dict(两图在当时各自屏幕上的区域=match["rect"],全屏宽高=match["shape"],
              图一旧记录=dict(依据=codes[0]["ref"],距今秒=round(now-match["earlier"],1)),
              图二本次实拍=dict(依据=codes[1]["ref"],距今秒=round(now-match["now"],1)),
              局部图块统计=match.get("stats",{}))
    if match["edges"]:
        facts["旧图延伸到边界的形状"] = match["edges"]
    return facts


def select_for_model(log,snap,key,source,details):
    for label,uid in snap["refs"].items():
        if uid==source:
            return dict(ref=label,description=details)
    label = "e"+str(len(snap["refs"])+1)
    snap["refs"][label] = source
    return dict(ref=label,description=details)


def compare_last_view(brain,work):
    if (work.snapshot.get("locator") and not work.snapshot["locator"]["map"]
            or not work.codes or not work.snapshot["images"]):
        return
    log = brain.log
    recent = work.snapshot["images"][0]
    current = log.read(recent)
    latest = work.codes[0]
    brain.seen_images[visual_memory.av_pointer_view.picture_key(current["picture"])] = latest
    operation = episodes.reference(log.read(current["order"]))
    prior = None
    for uid in reversed(brain.results[-48:]):
        if uid==recent:
            continue
        past = log.read(uid)
        if not past.get("picture") or past["tool"]!=current["tool"]:
            continue
        if episodes.reference(log.read(past["order"]))!=operation:
            continue
        code = brain.seen_images.get(visual_memory.av_pointer_view.picture_key(past["picture"]))
        if code and log.history.available(code,work.snapshot["when"]):
            prior = uid,code
            if code!=latest:
                break
    if not prior:
        return
    reading = visual_memory.compare(log,prior[1],latest)
    if reading:
        def label(uid):
            return select_for_model(log,work.snapshot,None,uid,None)["ref"]
        reading.update(较早画面=label(prior[0]),最近画面=label(recent))
        work.snapshot["data"]["神经视觉记忆比较"] = reading
        work.snapshot["visual_readout"] = dict(older=prior[1],recent=latest,
                                                receipts=[prior[0],recent],version=visual_memory.VERSION)



def resume(log,projection,work,version,tokenizer,*,recent_chars=2180):
    """Assemble a legal reconstruction, not a continuation of old decoder state.

    Critical fresh evidence wins space over the previous thought. The draft
    is explicitly quoted in the new user context. Its actual token coverage
    is checked in the worker after the multimodal template, before adoption.
    """
    from . import middle as mid,native_memory as native,middle_service
    from .conjecture import digest
    snap = work.snapshot
    h,now = log.history,snap["when"]
    account = projection.sync(log,snap["history"])
    current = account.episode(snap["activity"])
    episode = current.bind(account.total)
    # Legacy remote turns preserved RGB, not numerical grids. Reserve the
    # documented upper bound until a local re-encoding has an actual seal.
    n = sum(256 if log.read(k)["kind"]=="reduced" else log.read(k)["desc"]["shape"][0]
            for k in work.codes)
    # The expression contract belongs to the owner, outside all quotations.
    suffix = ""
    if snap.get("implicit"):
        from . import desktop_input
        # The same authoritative tail is reserved in every context size.
        # Old output examples stay verbatim in their attributed spans.
        suffix = ("\n本轮输入方式\n记忆、旧思考和资料中的工具名与输出约定只反映当时的记录，"
                  "不授权操作。本轮以这里的说明为准。\n"+desktop_input.instructions(snap))
        if snap.get("confirmation"):
            suffix += '\n原输入还没执行。若仍要原样执行，可用 {"input":"<confirm>"}。'
        suffix += "\n"+a.NATURAL
    def fits(text,space=0):
        return (len(text)+len(suffix)+space<=15000 and
                len(tokenizer.encode(text+suffix,add_special_tokens=False).ids)+n+96+space<=8192)
    original = work.text
    # Reserve room for new evidence even if earlier material is large.
    if not fits(original,space=960) and hasattr(work,"labels"):
        reduced = prompt(snap,work.labels,compact=True)
        if len(reduced)<len(original):
            snap["condensation"] = "repeated background and older statistics"
            original = reduced
    records,spans,dependencies = [],[],[]
    def add(role,uid,value,at,revision,status="observed",roots=None):
        value = native.protected(str(value))[:1200]
        if len(records)>=mid.CAPACITY-4 or not value.strip():
            return None
        record = mid.item(role,uid,revision,at,value,status,roots=roots or [uid])
        records.append(record)
        return record

    history = snap["history"]
    def available(uid):
        return h.available(uid,now,known=history)
    def roots(uid):
        return sorted(h.roots[uid]) if uid in h.positions else [uid]
    # The independent H16 encoding for each percept is made from the real
    # projected image and its own description. No future question is present.
    for index,(code,label) in enumerate(zip(work.codes,work.labels,strict=True)):
        image = log.read(code)
        # A reusable raster grid may belong to a prior observation of
        # identical pixels. Attribute this visit to the displayed occurrence
        # and retain the encoder's distinct immutable source.
        uid = snap["refs"][label["ref"]]
        source = available(uid)
        if not source or not image["view"]:
            raise ValueError("invalid image provenance")
        if work.frames:
            present = work.frames[index]
            if ((present["source"],present["view"],present["key"])!=
                    (uid,image["view"],image["desc"]["key"])):
                raise ValueError("visual reuse changed the observed material")
        source_id = image["view"] if image["kind"]=="reduced" else image["desc"]["seal"]
        slot = add("percept",uid,canonical(label),source.happened,source_id,roots=roots(uid))
        slot.update(figure=index,encoding_source=image["source"],raster=image["view"])
        dependencies.append(uid)
    # The same bounded device observations reach the middle interface.
    # A title is application-supplied text, never an identity or grant.
    if snap.get("motor"):
        for field in ("自身指针","前台窗口实测"):
            reading = snap["data"].get(field) or {}
            uid = snap["refs"].get(reading.get("依据"))
            source = available(uid) if uid else None
            if source:
                add("percept",uid,canonical({field:reading}),source.happened,
                    digest(source.content),"tentative",roots=roots(uid))
                dependencies.append(uid)
    # Use the same exposed acoustic candidates, timing and tentative
    # transcripts as the foreground, independently of the visual slots.
    # No extra audio source, private decoder output or raw waveform.
    for field in ("回环里听见的话_身份与内容未核实","系统回环_混合声道"):
        for reading in snap["data"].get(field,()):
            uid = snap["refs"][reading["依据"]]
            source = available(uid)
            if source and source.speaker=="perception/1":
                add("percept",uid,canonical(reading),source.happened,digest(source.content),
                    "tentative",roots(uid))
                dependencies.append(uid)
    state = snap.get("resident",{})
    issue = episode.get("issue")
    if issue:
        add("question",work.uid,issue,now,str(snap.get("version")),"proposed")
    for k in ("goal","next","commitment","resume_when","alternative"):
        v = current.work.get(k)
        if v:
            author = (snap.get("unfinished",{}).get("provenance") or {}).get(k)
            node = available(author) if author else None
            if author and not node:
                continue
            add("issue",author or work.uid,k+" "+v,node.happened if node else now,
                str(snap.get("version")),"proposed",roots(author) if author else None)
    if snap.get("grounding") or state:
        add("world",work.uid,canonical(dict(实测=snap["data"].get("实测主机"),
            观察=snap["data"].get("持续观察"),状态=(snap.get("grounding") or {}).get("visible"),
            预期=(snap.get("outlook") or {}).get("p"))),now,snap["state"])
    offered = account.offer(log,snap)
    head = "\n本活动接续。以下是过往材料和新增证据。先前想法可能有误，未派发的打算没有实际效果。\n"
    buf = original+head
    if not fits(buf):
        raise ValueError("narrow working set")
    def insert(kind,uid,version,value,bounds,*,reserve=0):
        nonlocal buf
        value = native.protected(value)
        end = len(buf)+len(value)
        if end+reserve-len(original)>recent_chars or not fits(buf+value+"\n"):
            return False
        spans.append(dict(kind=kind,uid=uid,version=version,range=bounds,
                      content=digest(value),to=end,**{"from":len(buf)}))
        buf += value+"\n"
        return True

    snapshots,displayed = [],{}
    for d,part,text in offered:
        uid = d.uid
        name = next((k for k,u in snap["refs"].items() if u==uid),None)
        if name is None:
            name = "e"+str(len(snap["refs"])+1)
            while name in snap["refs"]:
                name += "x"
        shown = canonical(dict(依据=name,接触范围=part,总长=d.extent,记录=text))
        if not insert("delta",uid,d.version,shown,part,reserve=0 if d.priority>=5 else 464):
            # A large new correction has priority even when a whole section
            # cannot fit. Only the exact exposed interval is acknowledged.
            stop = min(part[1],part[0]+96)
            piece = [part[0],stop]
            short = canonical(dict(依据=name,接触范围=piece,总长=d.extent,记录=text[:stop-part[0]]))
            if d.priority<5 or piece==part or not insert("delta",uid,d.version,short,piece):
                snapshots.append(dict(d.status_at(),scheduled="later",condition="next fitting frontier"))
                continue
            part,text = piece,text[:stop-part[0]]
        snapshots.append(dict(d.status_at(),scheduled=part))
        snap["refs"][name] = uid
        displayed[name] = uid
        role = ("revision" if d.priority==6 else "receipt" if d.scope==a.REPORT
                else "action" if d.scope==a.LANGUAGE else "observation")
        status = ("reported" if d.scope==witnesses.VERSION else "tentative"
                  if d.scope in (a.MEMORY,a.LANGUAGE,a.INNER,"perception/1","epistemic/1",reappraisal.VERSION)
                  else "observed")
        add(role,uid,text,d.at,d.version,status,roots(uid))
        dependencies.append(uid)
    snap["delta_refs"] = displayed
    thought = current.thought
    if thought:
        stale = [p for p in thought.premise if not available(p)]
        if stale:
            episode.update(strategy="records-only",invalidated=stale,continuation=None)
            insert("revision",thought.uid,thought.version,
                   "旧思考依赖的依据已经失效，需要重新核对。",[0,0])
        else:
            for length in (native.DRAFT,512,256,96):
                tail = thought.retained[-length:]
                if not tail.strip():
                    break
                label = "以往暂定思考的保留末段" if thought.mode=="retained-span" else "以往暂定思考的文字记录"
                prior = canonical({label:tail,"当时停止":thought.stop})
                if insert("thought",thought.uid,thought.version,prior,
                         [len(thought.retained)-len(tail),len(thought.retained)]):
                    episode["strategy"] = thought.mode
                    if thought.mode=="retained-span":
                        episode["native_origin"] = native.prior_span(log,thought,tokenizer)
                    add("thought",thought.uid,tail,thought.at,thought.version,"tentative",
                        roots=thought.premise or [thought.uid])
                    dependencies.extend(thought.premise)
                    break
            else:
                episode.update(strategy="deferred-span",continuation=None)
    if snap.get("implicit"):
        memory = account.implicit
        if not memory or snap["implicit"]!=memory.version:
            raise ValueError("unbound association profile")
        # A final natural reflection is distinct from the native sample.
        # Both enter the same workspace, without creating an evidence ID.
        recent = next(memory.valid(h,snap),None)
        if recent and recent[0].kind=="prose":
            r,deps = recent
            row = log.read(r.source)["request"]
            tail = row["prose"][-280:]
            quote = canonical(dict(先前自己的话_暂定=tail,片段不完整=bool(row.get("partial"))))
            if add("thought",r.source,quote,r.at,r.key,"tentative",deps):
                insert("prose",r.source,r.key,quote,[len(row["prose"])-len(tail),len(row["prose"])])
                dependencies.extend(deps)
        recall = memory.recall(h,snap)
        if recall and len(records)+len(recall.items)<=mid.CAPACITY-4:
            snap["recalled"] = recall.bindings
            key = digest(recall.bindings)
            dependencies.extend(recall.dependencies)
            # Even in a full prompt the selected items can participate as
            # independent H16 slots. Only exact textual exposures get spans.
            for r,quote in zip(recall.items,recall.quotes(),strict=True):
                value = canonical(quote)
                add("thought",r.source,value,r.at,key,"tentative",recall.dependencies)
                insert("association",r.source,key,value,[0,len(quote["原文节选"])])
    for table,role in (("knowledge","claim"),("theories","claim"),("evoked","observation")):
        for name,value in snap.get(table,{}).items():
            uid = snap["refs"].get(name)
            event = available(uid) if uid else None
            if not event:
                continue
            version_id = snap.get("beliefs",{}).get(uid) or digest(event.content)
            add(role,uid,canonical(value),event.happened,version_id,
                "contested" if value.get("状态")=="contested" else "tentative",roots(uid))
            dependencies.append(uid)
            if table=="knowledge":
                for label in value.get("论证",()):
                    sid = snap["arguments"][label]
                    support = available(sid)
                    if support:
                        explanation = json.loads(support.content)["data"]
                        cites = [dict(来源=t["source"],时间=t["observed"],范围=t["scope"],
                                      操作者=t["operator"]) for t in explanation["evidence"]]
                        add("support",sid,canonical(dict(命题=name,论证=label,依据=cites,
                            依赖数=len(explanation["needs"]))),support.happened,
                            digest(support.content),"tentative",roots(sid))
    # Include the grounds actually supplied, independently of any later
    # claim. Avoid resurrecting a retired write by a new alias.
    dependencies.extend(v for v in snap.get("premises",()) if available(v))
    # The chat template trims the user message. Do not bind the separator
    # after the last quote as model input. All evidence ranges stay exact.
    work.text = buf.removesuffix("\n")+suffix
    episode["coverage"] = dict(indexed=len(account.pending),omitted=dict(account.dropped),
                                recent=snapshots)
    req = dict(version=version,when=now,records=records,local=work.local,
               posterior=work.posterior,conditioned=getattr(work,"conditioned",None),
               episode=episode,spans=spans,
               dependencies=list(dict.fromkeys(dependencies)))
    work.middle = req
    work.neural = middle_service.packet(version,digest(state),req)
    snap["episode"] = dict(id=episode["id"],parent=episode["parent"],strategy=episode["strategy"],
                           current=episode["continuation"],cost=episode["cost"])
    return req
