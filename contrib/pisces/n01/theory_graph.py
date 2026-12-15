"""An open vocabulary of tentative, versioned explanations over one History.

This is a projection. The controller or a read-only replay supplies the
authoritative history. Only the occurrence of a proposal is known. No
natural-language claim here can create an observation or a proved literal.
"""
from dataclasses import asdict,dataclass
import json

from . import activities as a
from .basis import Cut,Record,name,timepoint
from .conjecture import canonical,digest


VERSION = "theory-graph/1"
CONCEPT = ("term","definition","scope","claim","alternative","prediction","question")
BRIDGE = ("left","right","relation","mapping","requires","preserves","test")
FORMS = {"concept":CONCEPT,"bridge":BRIDGE}


def phrase(s):
    if type(s)!=str or not s.strip() or len(s)>384 or "<|" in s:
        raise ValueError("expected one short phrase")
    return s.strip()


def names(items,limit=12):
    if type(items)!=list or len(items)>limit:
        raise ValueError("expected a bounded list of references")
    for key in items:
        name(key)
    if len(set(items))!=len(items):
        raise ValueError("duplicate reference")
    return tuple(items)


@dataclass(frozen=True)
class Anchor:
    uid: str
    seq: int
    payload: str

    @classmethod
    def bind(cls,event,history):
        record = history.read(event["uid"])
        if (record is None or record.speaker!=event["source"] or
                digest(["intake",asdict(record)])!=event["payload"]):
            raise ValueError("episode does not belong to this history")
        return cls(record.uid,timepoint(event["seq"]),event["payload"])


@dataclass(frozen=True)
class Entry:
    key: str
    family: str
    version: int
    kind: str
    uid: str
    cutoff: int
    at: int
    text: str
    refs: tuple[str,...]
    against: tuple[str,...]
    needs: tuple[str,...]
    replaces: str
    migration: str
    provenance: str
    parent: str

    @property
    def body(self):
        return json.loads(self.text)

    @property
    def seal(self):
        return digest(asdict(self))


class Graph:
    """Address versions, never silently move an old reference to a new concept.

    The append-only source is independent of the overlay. A revision retires
    the old version in this branch and invalidates dependent derivations via
    the existing provenance index. Independent accounts can coexist.
    """
    def __init__(self,history):
        if history.imagined:
            raise ValueError("an actual history is required")
        self.history = history
        self.entries = {}
        self.head = "0"*64
        self.last = 0

    def active(self,key,at=None):
        node = self.entries.get(key)
        if node is None:
            return False
        moment = self.last if at is None else timepoint(at)
        return moment>=node.at and bool(self.history.available(node.uid,moment))

    def view(self,keys):
        return {k:dict(kind=self.entries[k].kind,version=self.entries[k].version,
                       family=self.entries[k].family,content=self.entries[k].body,
                       status="candidate" if self.active(k) else "historical")
                for k in keys}

    def roots(self,key):
        return self.history.roots[self.entries[key].uid]

    def connected(self,key,limit=8):
        """Follow explicit shared dependencies and proposed bridges, not names."""
        if not self.active(key) or limit<1:
            return ()
        todo,seen = [key],{key}
        for x in todo:
            for y in (*self.entries[x].needs,*(k for k,n in self.entries.items() if x in n.needs)):
                if len(todo)>=limit:
                    break
                if y not in seen and self.active(y):
                    seen.add(y)
                    todo.append(y)
        return tuple(todo)

    def append(self,kind,proposal,visible,prior,cutoff,at,provenance):
        """Validate source, time, scope and ancestry, never semantic truth."""
        timepoint(cutoff)
        timepoint(at)
        name(provenance)
        if self.entries:
            prev = next(reversed(self.entries.values()))
            if cutoff<prev.cutoff or at<prev.at:
                raise ValueError("use a chronological branch")
        if kind not in FORMS or type(proposal)!=dict:
            raise ValueError("unknown form of explanation")
        allowed = {*FORMS[kind],"refs","against","needs","replaces","migration"}
        if set(proposal)-allowed or not set(FORMS[kind])<=proposal.keys():
            raise ValueError("incomplete or unrecognized statement")
        values = {k:phrase(proposal[k]) for k in FORMS[kind]}
        def resolve(field):
            result = []
            for key in names(proposal.get(field,[])):
                anchor = visible.get(key)
                if not isinstance(anchor,Anchor) or anchor.seq>cutoff:
                    raise ValueError("invisible or future evidence")
                src = self.history.available(anchor.uid,at)
                if (src is None or src.happened>at or src.speaker==VERSION or
                        digest(["intake",asdict(src)])!=anchor.payload):
                    raise ValueError("stale or unbound source")
                result.append(anchor.uid)
            return tuple(result)
        refs,against = resolve("refs"),resolve("against")
        if not refs or len(set(refs+against))!=len(refs+against):
            raise ValueError("supply distinct attributable grounds")
        needs = names(proposal.get("needs",[]),8)
        if kind=="bridge":
            if values["left"]==values["right"]:
                raise ValueError("a bridge needs two distinct ends")
            needs = tuple(dict.fromkeys((values["left"],values["right"],*needs)))
        old = proposal.get("replaces","")
        transfer = proposal.get("migration","")
        if type(old)!=str or (not old and transfer!=""):
            raise ValueError("unbound migration")
        supplied = set(prior)
        for dep in (*needs,*([old] if old else [])):
            if dep not in supplied or not self.active(dep,at):
                raise ValueError("cite only displayed, current versions")
        if kind=="bridge" and any(self.entries[values[k]].kind!="concept" for k in ("left","right")):
            raise ValueError("concept versions required")
        key = "T"+str(len(self.entries)+1)
        family,version = key,1
        history = self.history
        if old:
            base = self.entries[old]
            if base.kind!=kind or old in needs:
                raise ValueError("cannot depend on the version being replaced")
            transfer = phrase(transfer)
            if values==base.body and refs==base.refs and against==base.against and needs==base.needs:
                raise ValueError("no change")
            family,version = base.family,base.version+1
            # A decision in this branch is a receipt about the revision only.
            notice = "retire:"+base.uid
            history = history.commit(Record(notice,notice,at,("self",),"receipt",
                    canonical(dict(prior=old,reason=transfer)),cuts=(Cut(base.uid),),speaker=VERSION))
        parents = (*refs,*against,*(self.entries[k].uid for k in needs))
        if any(not history.available(uid,at) for uid in parents):
            raise ValueError("replacement still depends on the withdrawn claim")
        text = canonical(values)
        uid = "hypothesis:"+digest([self.head,kind,text,parents,old,transfer,at,cutoff,provenance])
        node = Entry(key,family,version,kind,uid,cutoff,at,text,refs,against,needs,old,transfer,
                     provenance,self.head)
        history = history.commit(Record(uid,uid,at,("self",),"derived",
                    canonical(asdict(node)),based_on=parents,speaker=VERSION))
        self.history,self.head,self.last = history,node.seal,at
        self.entries[key] = node
        return key


# These forms are optional. A tentative idea already has an occurrence in
# personal-reading/1 and does not need to be transcribed as a new event.
GUIDE = (
    "旧想法是自己的暂定理解，I 和 T 编号指某一版本。可只写普通 idea。"
    "若有依据建立可检验的概念，可在同一对象用 concept 字段，内填 "
    "term、definition、scope、claim、alternative、prediction、question 七段短文字。"
    "桥用 bridge，内填 left、right 两个概念编号及 relation、mapping、requires、preserves、test。"
    "两种均使用外层 refs 引用本轮材料，内可填 against 反例编号数组、needs 依赖版本数组。"
    "替换 T 版本须填 replaces 原编号和 migration 修订理由。提出概念或桥时不操作工具。")


class Notebook(Graph):
    """Incremental index over the ordinary Journal, with no second writer."""
    def __init__(self,history):
        super().__init__(history)
        from .knowledge import Index
        self.knowledge = Index()
        self.position = 0
        self.authors = {}
        self.origins = {}
        self.sync(history)

    def sync(self,history):
        from . import reappraisal,knowledge
        if history.version<self.position:
            raise ValueError("earlier history requires a fresh projection")
        self.history = history
        for event in history.events[self.position:]:
            self.position += 1
            if event.speaker==knowledge.VERSION:
                self.knowledge.accept(history,event)
                continue
            if event.speaker==reappraisal.VERSION:
                row = json.loads(event.content)
                if row["field"]!="idea":
                    continue
                # Preserve verbatim content, the actual source and any
                # independent support. No inferred concept or identity.
                key = "I"+str(self.position)
                node = Entry(key,key,1,"idea",event.uid,self.position,event.happened,
                    canonical({"idea":row["text"]}),event.based_on,(),(),"","",
                    row["author"],"")
            elif event.speaker==VERSION and event.kind=="derived":
                data = json.loads(event.content)
                for field in ("refs","against","needs"):
                    data[field] = tuple(data[field])
                node = Entry(**data)
                parents = (*node.refs,*node.against,*(self.entries[k].uid for k in node.needs))
                uid = "hypothesis:"+digest([self.head,node.kind,node.text,parents,node.replaces,
                        node.migration,node.at,node.cutoff,node.provenance])
                if (node.uid!=event.uid or uid!=node.uid or node.key in self.entries
                        or node.parent!=self.head or node.at!=event.happened
                        or not history.read(node.provenance,known=self.position-1)
                        or tuple(dict.fromkeys(parents))!=event.based_on):
                    raise ValueError("theory does not belong to this history")
                self.head = node.seal
            else:
                continue
            self.entries[node.key] = node
            self.authors.setdefault(node.provenance,[]).append(node.key)
            for uid in (*node.refs,*node.against):
                self.origins.setdefault(uid,[]).append(node.key)
            self.last = max(self.last,node.at)
        return self

    def consequences(self,log,snap):
        """Recover earlier interpretations for a *matched observation*.

        Proximity only selects which history to bring back. It never
        constructs a bridge, promotes a claim or supplies an action.
        """
        from . import sensory,av_state
        pairs = (snap.get("meaning") or {}).get("consequences",{}).get("matches",())
        if not pairs:
            return
        prior = {}
        links = {}
        h = self.history
        now,limit = snap["when"],snap["history"]
        for i,pair in enumerate(pairs,1):
            akey,bkey = pair["before"],pair["after"]
            if (pair["available"]>=now or not all(h.available(k,now,known=limit) for k in (akey,bkey))):
                continue
            sources = []
            for ref in (akey,bkey):
                r = h.read(ref,known=limit)
                sources.append(ref)
                if r.speaker==av_state.DERIVED:
                    v = log.read(ref)
                    source = sensory.root_key(v["capture_source"],v["sample"])
                    if h.available(source,now,known=limit):
                        sources.append(source)
                elif r.speaker==a.REPORT:
                    source = log.read(ref)["order"]
                    if h.available(source,now,known=limit):
                        sources.append(source)
            label = "w"+str(i)
            keys = list(dict.fromkeys(k for s in sources for k in
                    (*self.origins.get(s,()),*self.authors.get(s,()))))
            keys = [k for k in keys if self.active(k,now)
                    and h.available(self.entries[k].uid,now,known=limit)]
            links[label] = keys
            prior[label] = dict(当时操作=pair["tool"],距回执或观测秒=round(
                   (now-h.read(bkey,known=limit).happened)/1.e6,2),
                   前后内容距离=round(pair["movement"],4))
            if pair["tool"] and h.read(bkey,known=limit).speaker==a.REPORT:
                from .working_memory import receipt_facts
                receipt = log.read(bkey)
                order = receipt["order"]
                if h.available(order,now,known=limit):
                    # Preserve the selected episode's observed outcome and
                    # the exact issuing actor. The goal is not a measurement.
                    request = log.read(order)
                    if request["request"]["tool"]!=pair["tool"] or receipt["tool"]!=pair["tool"]:
                        raise ValueError("recalled operation does not match its receipt")
                    origin = next((k for k,u in snap["refs"].items() if u==order),"origin"+str(i))
                    if snap["refs"].setdefault(origin,order)!=order:
                        raise ValueError("ambiguous historical actor")
                    prior[label]["当时回执"] = dict(结果=receipt["status"],
                        **receipt_facts(log,receipt,now,lambda uid:origin))
            trial = snap.get("reuse",{}).get(bkey)
            if (trial and trial["measured"]<now
                    and h.available(trial["target"],now,known=limit)
                    and h.available(trial["view"],now,known=limit)):
                test = "s"+str(i)
                snap["refs"][test] = trial["view"]
                prior[label]["后来一次预测的检验"] = dict(依据=test,
                    条件=trial["tool"] or "无操作",去掉同内容经历的段数=trial["excluded"],
                    去掉后误差增量=round(trial["improvement"],6))
            if pair["cost"]:
                prior[label]["当时发起至回执秒"] = round(pair["cost"][0],3)
            snap["refs"][label] = bkey
        if not prior:
            return
        preferred = list(dict.fromkeys(k for group in links.values() for k in group))
        if preferred:
            # Keep the same finite graph allotment and immutable read boundary.
            # Only keys actually shown may be used as a theory reference.
            for k in snap.get("theories",{}):
                snap["refs"].pop(k,None)
            recalled = [snap["refs"][k] for k in snap.get("evoked",{})]
            self.offer(snap,recalled,associated=preferred)
        for label,keys in links.items():
            shown = [k for k in keys if k in snap.get("theories",{})]
            if shown:
                prior[label]["当时的关联解释"] = shown
                for k in shown:
                    node = self.entries[k]
                    if node.kind!="idea" or len(node.body["idea"])>160:
                        continue
                    cases = snap.setdefault("reviews",{})
                    if not any(v["uid"]==node.uid for v in cases.values()):
                        cases["r"+str(len(cases)+1)] = dict(uid=node.uid,
                            visible=dict(来自旧观察=label,类别="idea",当时写下=node.body["idea"]))
        snap["analogues"] = prior
        self.sources(snap)

    def sources(self,snap):
        """Link to evidence already in this view, including repeated citations.

        These are exact references, not inferred agreement or new support.
        Never restore a withdrawn version or silently substitute a newer one.
        """
        at,limit = snap["when"],snap["history"]
        h = self.history
        refs = snap["refs"]
        aliases = {}
        for label,uid in refs.items():
            if h.available(uid,at,known=limit):
                aliases.setdefault(uid,label)
        linked = {}
        def point(label,grounds,opposed=()):
            edges = {}
            for key,group in (("原依据",grounds),("原反例",opposed)):
                visible = [aliases[u] for u in group if u in aliases]
                if visible:
                    edges[key] = visible
            if edges:
                linked[label] = edges
        for label in snap.get("theories",{}):
            node = self.entries[label]
            point(label,node.refs,node.against)
        for label in snap.get("evoked",{}):
            r = h.available(refs[label],at,known=limit)
            if r and r.speaker in (a.ACTOR,a.INNER):
                point(label,json.loads(r.content).get("refs",()))
        snap["source_links"] = linked

    def offer(self,snap,evoked=(),budget=1240,*,associated=()):
        """Bring linked versions alongside current sources; never reassert them."""
        at = snap["when"]
        preferred = list(associated)+[k for uid in (*evoked,*snap["refs"].values())
                     for k in self.authors.get(uid,())]
        explicit = [k for k in reversed(self.entries) if self.entries[k].kind!="idea"]
        self.last = max(self.last,at)
        offered = {}
        for root in dict.fromkeys([*preferred,*explicit,*reversed(self.entries)]):
            if root in offered or not self.active(root,at):
                continue
            for key in self.connected(root):
                if key in offered:
                    continue
                node = self.entries[key]
                value = dict(类型=node.kind,内容=node.body,依赖=list(node.needs),
                             版本=node.version,来源数=len(node.refs),反例数=len(node.against),
                             距今秒=round((at-node.at)/1.e6,1))
                cost = len(canonical(value))+len(key)+5
                if cost<=budget:
                    budget -= cost
                    offered[key] = value
                    snap["refs"][key] = node.uid
            if budget<100 or root not in preferred and self.entries[root].kind=="idea":
                break
        snap["theories"] = offered

    def draft(self,history,request,snap,author,at):
        """Validate in a disposable fork. A rejected draft never retires a claim."""
        if any(k in request for k in ("claim","support","revision")):
            self.sync(history)
            return self.knowledge.draft(history,request,snap,author,at)
        chosen = [k for k in FORMS if k in request]
        if not chosen:
            return ()
        if len(chosen)!=1 or request.get("tool") or a.revisions(request):
            raise ValueError("一次提交一个概念或一座桥，不能同时执行或另作更正")
        kind, = chosen
        raw = request[kind]
        if (type(raw)!=dict or not request.get("refs") or "refs" in raw
                or any(k not in FORMS[kind] and k not in
                    ("against","needs","replaces","migration") for k in raw)):
            raise ValueError("概念或桥需要外层 refs 和完整的内部字段")
        self.sync(history)
        proposal = dict(raw,refs=request["refs"])
        anchors = {}
        for field in ("refs","against"):
            keys = list(a.labels(proposal.get(field,[]),field,figures=True))
            proposal[field] = keys
            for key in keys:
                uid = a.reference(key,snap)
                r = history.available(uid,at,known=snap["history"])
                if r is None:
                    raise ValueError("当前快照没有该依据")
                anchors[key] = Anchor(uid,history.positions[uid]+1,digest(["intake",asdict(r)]))
        branch = Graph(history)
        branch.entries = self.entries.copy()
        branch.head,branch.last = self.head,self.last
        branch.append(kind,proposal,anchors,snap.get("theories",{}),snap["history"],at,author)
        return tuple(branch.history.events[history.version:])

    @staticmethod
    def publish(log,records):
        for r in records:
            # Use the same writer, transaction and payload as the owning reflection.
            log.record(r.uid,r.speaker,json.loads(r.content),r.based_on,at=r.happened,
                       kind=r.kind,cuts=r.cuts)


def present(log,graph,cursor,snap):
    """Resolve actual memories, preserving uncertainty and their distinct clocks."""
    from . import reappraisal as review
    at = snap["when"]
    h = log.history
    evoked = (cursor.episodes.retrieve(cursor.state.reference,h,at,cursor.banned)
              if cursor else [])
    retrieved = {}
    for uid,score in evoked:
        r = h.read(uid)
        row = log.read(uid)
        label = "m"+str(len(retrieved)+1)
        entry = dict(相似度非概率=score,距当时秒=round((at-r.happened)/1.e6,1))
        if r.speaker==a.REPORT:
            entry.update(来源="实际回执",工具=row["tool"],结果=row["status"])
        else:
            req = row["request"]
            text = {k:a.clean(req[k],104) for k in ("question","goal","finding","idea","tool")
                    if req.get(k) and review.retained(h,uid,k,at)}
            if not text:
                continue
            entry.update(来源="自己的提案" if r.speaker==a.ACTOR else "自己的旧判断",
                         活动=row.get("activity"),当时原文节选=text)
            for field in review.FIELDS:
                ref = review.claim(uid,field)
                if field in text and h.available(ref,at) and len(req[field])<=160:
                    candidates = snap.setdefault("reviews",{})
                    if not any(v["uid"]==ref for v in candidates.values()):
                        candidates["r"+str(len(candidates)+1)] = dict(uid=ref,visible=dict(
                            来自回忆=label,类别=field,当时写下=req[field]))
        snap["refs"][label] = uid
        retrieved[label] = entry
    if retrieved:
        snap["evoked"] = retrieved
    graph.sync(h).offer(snap,[uid for uid,_ in evoked])
    graph.sources(snap)
    if snap.get("middle"):
        graph.knowledge.offer(h,snap)
