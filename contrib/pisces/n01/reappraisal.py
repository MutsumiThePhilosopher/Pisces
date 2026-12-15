"""Revisit personal readings of an actually displayed image.

A shared raster permits comparison, never identity, agreement or attribution.
Keep the occurrence of an utterance and its independently revisable content
distinct. All authoritative records belong to the existing trajectory.
"""
from collections import deque
import json

from . import activities as a
from .basis import Cut
from .conjecture import canonical


VERSION = "personal-reading/1"
REVISION = "personal-revision/1"
FIELDS = ("finding","idea")


def claim(author,field):
    return "reading:"+field+":"+author


def retained(history,author,field,now):
    """Old observations without a per-field reading remain historical."""
    key = claim(author,field)
    return not history.read(key) or bool(history.available(key,now))


def target(request,snap):
    keys = targets(request,snap)
    return keys[0] if len(keys)==1 else keys or None


def targets(request,snap):
    return [snap["reviews"][key]["uid"] for key in a.revisions(request)]


def check(history,request,snap,refs,now):
    """Use explicit, independent new grounds. Do not edit the source record."""
    for old in targets(request,snap):
        entry = history.available(old,now)
        if not entry or entry.speaker!=VERSION or entry.kind!="derived":
            raise ValueError("这条旧判断已失去依据，不能再修订")
        author = json.loads(entry.content)["author"]
        if any(old in history.lineage[r] or author in history.lineage[r] for r in refs):
            raise ValueError("修正不能建立在被撤回的判断上")
    if any(request.get(k) for k in FIELDS):
        prior = set()
        for uid in refs:
            obj = history.read(uid)
            if not obj or obj.kind=="proposal":
                raise ValueError("无法用此引用建立判断")
            prior.update(history.lineage[uid])
        if len(prior)>127:
            raise ValueError("这次引用范围太大，请只选最相关的依据")


def write(log,author,row,snap):
    """Inside the very same transaction as proposal or reflection."""
    req = row["request"]
    old = target(req,snap)
    if old:
        log.record("correction:"+author,REVISION,
                   dict(kind="correction",author=author,earlier=old,
                        replacements=[claim(author,k) for k in FIELDS if req.get(k)]),
                   kind="receipt",cuts=[Cut(uid) for uid in targets(req,snap)])
    for field in FIELDS:
        if req.get(field):
            log.record(claim(author,field),VERSION,
                       dict(kind="reading",author=author,field=field,text=req[field],
                            explicit=bool(req.get("refs")),corrects=old),
                       row["refs"] or [row["turn"]])


def shown(snap,frames,labels):
    """Bindings use this occurrence, not the first use of a cached encoding."""
    return [dict(view=f["view"],shape=f["shape"],ref=label["ref"])
            for f,label in zip(frames,labels,strict=True)
            if snap["refs"][label["ref"]]==f["source"]]


def verify(snap,codes,read):
    if "shown" not in snap:
        return
    if len(snap["shown"])!=len(codes):
        raise ValueError("different number of displayed figures")
    for figure,key in zip(snap["shown"],codes):
        src = read(key)
        expected = src["raster"] if src["kind"]=="impression" else src["desc"]["shape"]
        if (figure["view"]!=src["view"] or figure["shape"]!=expected
                or figure["ref"] not in snap["refs"]):
            raise ValueError("displayed content differs from recorded input")


def key(figure):
    return (figure["view"],tuple(figure["shape"]))


def excerpts(snap):
    """Intern verbatim quotations only; never merge their occurrences or grounds."""
    index = {}
    if snap.get("quotation_format")=="references/1":
        for code,entry in snap.get("reviews",{}).items():
            index.setdefault(entry["visible"]["当时写下"],code)
    return index


def quote(index,text,own=None):
    key = index.get(text) if type(text)==str else None
    return dict(原文同=key) if key and key!=own else text


def alternatives(snap):
    rows = {code:entry["visible"] for code,entry in snap["reviews"].items()}
    index = excerpts(snap)
    if index:
        rows = {code:{**row,"当时写下":quote(index,row["当时写下"],code)}
                for code,row in rows.items()}
    return canonical(rows).replace("<|","＜｜")


def reminder(snap):
    if not snap.get("reviews"):
        return ""
    material = ("\n以下是由当前状态或相同画面唤起的旧说法。"
            "旧图号只在当时有效。说法可能互补、有误，或指向不同事物。重复不增加证据。\n"
            +alternatives(snap))
    if snap.get("implicit"):
        return material
    return (material+"\n已经记过的内容不必复述。若我确需撤回旧判断，可用 corrects 填其编号或编号数组，"
            "同时用 finding 或 idea 写修正，refs 引用本轮独立依据。修正时不操作工具。"
            "没有变化用 {}。")


class Readings:
    """A bounded, replayable index into model-authored claims.

    Only compare alternative descriptions of actual matching input, keeping
    the old event and its timestamp. A lexical difference is not a conflict.
    """
    def __init__(self,log):
        self.log = log
        self.rows = deque(maxlen=1024)
        self.recent = deque(maxlen=24)
        self.current = None

    def bind(self,turn,snap,codes):
        verify(snap,codes,self.log.read)
        self.current = turn,snap.get("shown",()),snap["refs"]
        self.recent.append({entry["uid"] for entry in snap.get("reviews",{}).values()})

    def annotate(self,uid,row):
        if self.current is None or self.current[0]!=row["turn"]:
            return
        _,figures,labels = self.current
        request = row["request"]
        # On multi-image turns do not infer which image was considered
        # from a default set of references chosen by the workspace.
        explicit = bool(request.get("refs"))
        exposures = {key(frame):i for i,frame in enumerate(figures,1)
                     if (explicit and labels[frame["ref"]] in row["refs"])
                     or (not explicit and len(figures)==1)}
        if not exposures:
            return
        for field in reversed(FIELDS):
            ident = claim(uid,field)
            if request.get(field) and self.log.history.read(ident):
                self.rows.append((exposures,dict(uid=ident,author=uid,when=row["produced"],
                    field=field,explicit=explicit,text=request[field])))

    def offer(self,snap,frames,labels):
        if not frames:
            return
        snap["shown"] = figures = shown(snap,frames,labels)
        if len(figures)!=len(frames):
            raise ValueError("unbound image source")
        if snap.get("investigating") or snap.get("overlap") or snap.get("focus",{}).get("pursued"):
            return
        # Recollection need not dominate the ongoing visual stream.
        if any(list(self.recent)[-3:]):
            return
        now = snap["when"]
        recent = set().union(*self.recent)
        for i,image in enumerate(figures,1):
            selected = []
            for seen,item in reversed(self.rows):
                if key(image) not in seen or item["uid"] in recent or len(item["text"])>160:
                    continue
                if (item["when"]>now or not self.log.history.available(item["uid"],now)
                        or any(item["author"]==j["author"] or item["text"]==j["text"]
                               or item["field"]!=j["field"] for j in selected)):
                    continue
                if sum(len(j["text"])+100 for j in selected)+len(item["text"])+100>640:
                    break
                selected.append(dict(item,number=seen[key(image)]))
            if len(selected)<2:
                continue
            reviews = snap.setdefault("reviews",{})
            for j,item in enumerate(reversed(selected),1):
                detail = dict(当前图号=i,当前画面依据=image["ref"],
                              相同画面在当时的图号=item["number"],
                              距当时秒=round((now-item["when"])/1.e6,1),
                              当时显式引用该来源=item["explicit"],类别=item["field"],
                              当时写下=a.clean(item["text"],160))
                if not any(v["uid"]==item["uid"] for v in reviews.values()):
                    reviews["r"+str(len(reviews)+1)] = dict(uid=item["uid"],visible=detail)
            return
