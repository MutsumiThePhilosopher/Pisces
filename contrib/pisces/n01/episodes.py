"""Read-only working memory over actual proposals, costs and outcomes.

Group identical requests by their complete operational arguments. Deliberate
resampling is always possible. Neither the group nor an estimated trend
allows or disallows an operation. The owner controls all status transitions.
"""
from collections import Counter
from statistics import median

from . import activities as a,physiology
from .conjecture import canonical,digest


VERSION = "episode-view/1"


def readings(vitals):
    labels = {"free":"可用磁盘MiB","headroom":"内存余量MiB","uptime":"本机启动秒数"}
    return {labels[i.metric]:(None if i.value is None else round(i.value/physiology.MIB,1)
            if i.unit=="bytes" else round(i.value,1)) for i in vitals if i.metric in labels}


def summary(receipt,limit=170):
    """Return effective values before envelope metadata, never sliced JSON keys."""
    result = receipt["result"]
    if receipt.get("status")!="confirmed":
        return dict(情况=a.clean(result.get("reason",receipt["status"]),limit))
    if receipt["tool"]=="measure" and "readings" in result:
        return readings([physiology.InteroceptionEvent(**i) for i in result["readings"]])
    if receipt["tool"]=="find":
        return dict(匹配数=len(result.get("matches",[])))
    if receipt.get("picture"):
        return dict(像素=receipt["picture"]["shape"])
    if "text" in result:
        return a.clean(result["text"],limit)
    # Transport and unrelated identifiers cannot represent the result of a request.
    useful = {k:v for k,v in result.items() if k not in
               ("transport_s","history_through","queried","effect","sha256","clock","id","seal")}
    return a.clean(canonical(useful),limit)


def reference(proposal):
    request = proposal["request"]
    if "ref" in request["args"] or "point" in request["args"]:
        return proposal.get("bound_arguments",proposal["planned"])
    return digest([proposal.get("scope"),request["tool"],request["args"]])


def signature(row):
    """Only compare a confirmed payload on the same tool. Timestamps are
    still displayed separately, and equality says nothing about unseen data."""
    if row["status"]!="confirmed":
        return None
    if row.get("picture"):
        return row["picture"]["seal"]
    if row["tool"]=="measure":
        return digest({k:v for k,v in summary(row).items() if "MiB" in k})
    body = {k:v for k,v in row["result"].items() if k not in (
            "transport_s","observed","queried","history_through","utc")}
    return digest(body)


def recent(log,keys,name,at):
    """Expose time spent and observed change without declaring the goal achieved."""
    if not keys:
        return {}
    latest = keys[-1]
    head = log.read(latest)
    proposal = log.read(head["order"])
    group = reference(proposal)
    matching = []
    prior = []
    prefix = True
    cost = 0.
    for key in reversed(keys[-48:]):
        receipt = log.read(key)
        p = log.read(receipt["order"])
        if prefix and group==reference(p):
            matching.append((key,receipt))
            cost += p.get("work_seconds",0.)
            continue
        prefix = False
        if len(prior)<3:
            item = dict(依据=name(key),工具=receipt["tool"],结果=receipt["status"],
                        距今秒=round((at-receipt["arrived"])/1e6,1))
            if receipt["tool"] not in a.REST:
                item["得到"] = summary(receipt,110)
            prior.append(item)
        if len(prior)==3:
            break
    out = {}
    if prior:
        out["更早的回执_近到远"] = prior
    if len(matching)>1:
        key,first = matching[-1]
        diff = dict(工具=head["tool"],连续同参次数=len(matching),最早依据=name(key),最新依据=name(latest),
                    两次间隔秒=round((head["arrived"]-first["arrived"])/1e6,2),
                    期间各状态=dict(Counter(x["status"] for _,x in matching)),
                    最早结果=summary(first),最新结果=summary(head))
        if len(matching)==48:
            diff["截断在最近次数"] = 48
        if cost:
            diff["已记录决策用时秒"] = round(cost,1)
        value = signature(head)
        if value:
            identical = [key for key,row in matching if signature(row)==value]
            scope = ("原始所取像素" if head.get("picture") else
                     "磁盘及内存数值" if head["tool"]=="measure" else "返回内容")
            diff["和最新一次完全相同的次数_含本次"] = len(identical)
            diff["比对范围"] = scope
            diff["与上一次相同"] = signature(matching[1][1])==value
            diff["上次依据"] = name(matching[1][0])
        plans = [log.read(row["order"])["request"] for _,row in matching]
        if plans[0].get("expect"):
            diff["同一预期出现次数"] = sum(p.get("expect")==plans[0]["expect"] for p in plans)
        if plans[0].get("question"):
            diff["同一问题出现次数"] = sum(p.get("question")==plans[0]["question"] for p in plans)
        diff["已观察范围"] = "只比较这些回执，不排除中间有变化"
        out["连续相同请求实况"] = diff
    if proposal["request"].get("expect"):
        out["事前预期_仍需比对"] = a.clean(proposal["request"]["expect"],200)
    return out


class Effort:
    """Elapsed work and returns by originating activity, never an action score.

    Read only committed events. A delayed result belongs to the activity that
    requested it, even if the foreground has changed. Passive evidence and
    unissued actions do not become tool observations.
    """
    def __init__(self):
        self.through = 0
        self.pending = {}
        self.totals = {}
        self.last_field = {}

    def sync(self,log):
        events = log.history.events
        for index in range(self.through,len(events)):
            item = events[index]
            if item.speaker not in (a.LANGUAGE,a.REPORT):
                continue
            x = log.read(item.uid)
            if item.speaker==a.REPORT:
                if x["tool"] in a.REST:
                    continue
                key = log.read(x["order"]).get("activity")
                cost = self.totals.setdefault(key,Counter())
                cost["receipts"] += 1
                if x["status"]=="confirmed":
                    cost["confirmed"] += 1
                    cost["picture"] += int(bool(x.get("picture")))
                if x.get("actual_start") and x.get("actual_end"):
                    cost["device_us"] += x["actual_end"]-x["actual_start"]
                    cost["timed"] += 1
                continue
            if x["kind"]=="started":
                self.pending[item.uid] = x.get("activity")
            elif x["kind"]=="inference":
                key = self.pending.get(x["turn"])
                cost = self.totals.setdefault(key,Counter())
                cost["operations"] += 1
                cost["us"] += x["delivered"]-x["asked"]
                cost["plans"] += int(x["op"]=="plan")
                result = x.get("result") or {}
                if x["op"]=="plan" and not x.get("cancelled") and result.get("tokens"):
                    cost["complete"] += 1
                    native = result.get("deliberation")
                    if native:
                        cost["deliberations"] += 1
                        cost["natural"] += int(native["closed"])
                    fields = tuple(result.get("pixels") or ())
                    if fields:
                        cost["visual"] += 1
                        if self.last_field.get(key)==fields:
                            cost["same"] += 1
                        self.last_field[key] = fields
                    else:
                        self.last_field.pop(key,None)
            elif x["kind"]=="end":
                key = self.pending.pop(x["turn"],None)
                cost = self.totals.setdefault(key,Counter())
                cost["rejected"] += int(x["status"]=="rejected")
        self.through = len(events)

    def reading(self,log,activity):
        self.sync(log)
        if not activity:
            return None
        c = self.totals.get(activity,Counter())
        return dict(统计范围="按活动编号累计，含此前目标",前台思考次数=c["plans"],
                    其中协议退回=c["rejected"],
                    完成生成=c["complete"],其中附图=c["visual"],
                    图组与本活动上次完成时逐像素相同=c["same"],
                    带独立思考段=c["deliberations"],其中自然结束=c["natural"],
                    推理累计秒=round(c["us"]/1e6,2) if c["operations"] else None,
                    主动操作回执=c["receipts"],实测确认=c["confirmed"],带图确认=c["picture"],
                    操作计时覆盖=c["timed"],
                    操作累计秒=round(c["device_us"]/1e6,2) if c["timed"] else None)


def expense(rows):
    samples = [x for x in rows if x["op"]=="plan" and not x.get("cancelled")
               and x.get("result",{}).get("tokens")]
    if not samples:
        return None
    last = samples[-1]
    def mode(x):
        r = x["result"]
        return [r.get("output_device"),(r.get("deliberation") or {}).get("budget")]
    similar = [x for x in samples if mode(x)==mode(last)]
    return dict(上次决策秒=round((last["delivered"]-last["asked"])/1e6,2),
                最近完成次数=len(samples),
                典型计算秒=round(median(x["report"]["cost"]["elapsed"] for x in samples),2),
                上次设备与思考额度=mode(last),同配置样本数=len(similar),
                同配置端到端秒中位数=round(median((x["delivered"]-x["asked"])/1e6 for x in similar),2),
                这些推理的CPU秒=round(sum(x["report"]["cost"]["controller"] for x in samples),1))
