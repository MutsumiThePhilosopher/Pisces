"""Bounded cognitive projection over the one ordinary journal.

Exposure, actual presentation, interpretation and effects have separate
frontiers. Re-reading this projection cannot create a decision or a lease.
"""
from collections import Counter, OrderedDict
from hashlib import sha256
import json

from . import activities as a,episodes as ep,operations,reappraisal,witnesses
from .conjecture import digest,canonical
from .trajectory import attachment,materialize

VERSION = "reasoning-episode/1"
LIMIT = 192
DRAFT = 896


def archive(db,where,through):
    """Match the prior owner's optional observations. Never invent token IDs."""
    from .experience_contract import index
    turns,*_ = index(db,through)
    by_prompt = {}
    for turn,p in turns.items():
        if all(k in p for k in ("working","started","plan","end")):
            by_prompt.setdefault(p["working"][1]["prompt"],[]).append((turn,p))
    matched = {}
    for file in sorted(where.glob("*.json")):
        if file.is_symlink() or file.stat().st_mode&0o077:
            raise PermissionError("private archive required")
        d = json.loads(file.read_bytes())
        options = by_prompt.get(d["prompt"],[])
        if len(options)!=1:
            continue
        turn,p = options[0]
        record,plan = p["plan"]
        y = plan["result"]
        if not (p["started"][1]["model"]==d["model"] and plan.get("draft")==d["final_sha256"]
                and d["text_sha256"]==sha256(d["text"].encode()).hexdigest()
                and d["ended"]<=plan["delivered"] and d["generation"]==y.get("deliberation")
                and d["images"]==y.get("pixels") and d.get("sampling")==y.get("sampling")
                and (y.get("neural") or {}).get("read")==d.get("read")):
            continue
        ctx = json.loads(materialize(db,p["working"][1]["request"]))["context"]
        matched[turn] = dict(uid=record["uid"],prompt=d["prompt"],revision=d["model"],
                      digest=d["text_sha256"],text=d["text"][-DRAFT:],
                      original_ids=None,boundary=d["generation"],final=d["final_sha256"],
                      dependencies=list(dict.fromkeys(ctx["refs"].values())),
                      answer_prefix=d.get("answer_start"),mode="legacy-observed-text")
    return dict(through=through,entries=matched,files=len(list(where.glob("*.json"))))


def read_blob(log,key):
    return json.loads(materialize(log.db,key))


def prior_span(log,thought,tokenizer):
    """Recover the previous model's actual retained IDs, never re-encode a guess.

    The new template quotes their decoded text. It may have a different
    tokenization, in particular across whitespace, a split Unicode sequence,
    or escaped delimiters. Preserve the correspondence and distinguish both
    ranges. Legacy observations cannot be used to manufacture a token span.
    """
    if thought.mode!="retained-span" or not thought.blob:
        raise ValueError("no prior native span")
    part = read_blob(log,thought.blob)
    phase = part["native"]["phases"]["thinking"]
    ids = phase["retained"]
    end = len(phase["sampled"])-int(bool(phase.get("closed")))
    start = end-len(ids)
    if (not ids or not 0<=start<end or ids!=phase["sampled"][start:end]
            or len(ids)>DRAFT or part["model"]!=thought.version
            or part["turn"]!=thought.turn or part["activity"]!=thought.activity
            or phase["text"]!=thought.retained):
        raise ValueError("changed native span")
    if tokenizer.decode(ids,skip_special_tokens=False)!=phase["text"]:
        raise ValueError("incompatible decoder for prior span")
    return dict(segment=thought.uid,blob=thought.blob,version=part["model"],
                samples=[start,end],token_ids=digest(ids),text=digest(phase["text"]))


def verify_prior(db,context,text):
    """Check that the newly exposed quote is a slice of the earlier pass."""
    episode = context["episode"]
    binding = episode.get("native_origin")
    spans = [s for s in context["spans"] if s["kind"]=="thought"]
    if not binding:
        if spans and episode["strategy"]=="retained-span":
            raise ValueError("missing prior native evidence")
        return
    if len(spans)!=1 or episode["strategy"]!="retained-span":
        raise ValueError("invalid carry strategy")
    span, = spans
    older = json.loads(materialize(db,binding["blob"]))
    phase = older["native"]["phases"]["thinking"]
    ids = phase["retained"]
    end = len(phase["sampled"])-int(bool(phase.get("closed")))
    first,last = span["range"]
    tail = phase["text"][first:last]
    if (span["uid"]!=binding["segment"] or span["uid"]!=episode["continuation"]
            or span["version"]!=binding["version"] or older["model"]!=binding["version"]
            or older["episode"]!=episode["id"] or binding["samples"]!=[end-len(ids),end]
            or not ids or ids!=phase["sampled"][end-len(ids):end]
            or binding["token_ids"]!=digest(ids) or binding["text"]!=digest(phase["text"])
            or not 0<=first<last==len(phase["text"]) or
            json.loads(text[span["from"]:span["to"]])["以往暂定思考的保留末段"]!=protected(tail)):
        raise ValueError("changed prior thought or exposed slice")


def segment(work,native,reason,delivered):
    """Verify a complete or interrupted native pass without side effects."""
    cfg = work.middle
    if not cfg:
        raise ValueError("unbound episode")
    if native is None:
        native = dict(stop=reason,phases={},missing=True)
    elif (native["seal"]!=digest({k:v for k,v in native.items() if k!="seal"}) or
            native["request"]!=work.neural["seal"] or native["version"]!=cfg["version"]
            or native["prompt"]!=digest(work.text) or native["source"]!=cfg["episode"]
            or native["material"]!=digest(cfg)):
        raise ValueError("segment crossed an input or parameter frontier")
    phases = native["phases"]
    if set(phases)-{"thinking","answer"} or "answer" in phases and "thinking" not in phases:
        raise ValueError("unexpected decoding phase")
    if "answer" in phases:
        a0,a1 = phases["thinking"],phases["answer"]
        if (not a0["complete"] or a0["input"]+a0["sampled"]+a0["appended"]!=a1["input"]
                or a0["consumed_on_rebuild"]!=(len(a0["sampled"]) if a1["steps"] else 0)):
            raise ValueError("invalid causal continuation")
    presented = []
    charge = dict(us=max(0,delivered-work.asked),plans=1)
    for k,p in phases.items():
        length = len(p["input"])
        forwarded = p["forwarded_samples"]
        if (len(p["mask"])!=length or forwarded!=max(0,p["steps"]-1)
                or p["forwarded"]!=(length+forwarded if p["steps"] else 0)
                or forwarded>len(p["sampled"]) or p["pending"]!=p["sampled"][forwarded:]
                or len(p["pending"])>1 or not p["steps"] and p["presented"]
                or p["complete"] and (len(p["sampled"])!=p["steps"] or not p["steps"]
                    or p["read_steps"]!=p["steps"] or p["matrix_steps"]!=p["steps"])):
            raise ValueError("token ledger mismatch")
        if k=="thinking":
            raw = p["sampled"][:-1] if p.get("closed") else p["sampled"]
            if p["retained"]!=raw[-DRAFT:]:
                raise ValueError("retained outside native sample")
        if p["steps"]:
            if len(p["presented"])!=len(cfg["spans"]):
                raise ValueError("missing evidence")
            for source,v in zip(cfg["spans"],p["presented"],strict=True):
                if (source!={k:x for k,x in v.items() if k not in ("begin","end","tokens")}
                        or not 0<=v["from"]<v["to"]<=len(work.text)
                        or digest(work.text[v["from"]:v["to"]])!=v["content"]
                        or not 0<=v["begin"]<v["end"]<=length
                        or not all(p["mask"][v["begin"]:v["end"]])
                        or digest(p["input"][v["begin"]:v["end"]])!=v["tokens"]):
                    raise ValueError("false token coverage")
            if presented and presented!=p["presented"]:
                raise ValueError("premise changed in the same segment")
            presented = p["presented"]
        charge[k] = len(p["sampled"])
        charge["forwarded"] = charge.get("forwarded",0)+p["forwarded"]
    if native.get("stop") in ("complete","answer-limit"):
        if (set(phases)!={"thinking","answer"} or not all(v["complete"] for v in phases.values())
                or len(presented)!=len(cfg["spans"])):
            raise ValueError("incomplete handoff")
    episode = cfg["episode"]
    part = dict(version=VERSION,turn=work.uid,episode=episode["id"],activity=episode["activity"],
              parent=episode["parent"],input_manifest=work.binding,
              model=cfg["version"],state=work.snapshot["state"],bank=digest(native.get("memory")),
              when=delivered,cost=charge,lifetime=dict(Counter(episode["lifetime"])+Counter(charge)),
              cumulative=dict(Counter(episode["cost"])+Counter(charge)),
              remaining=episode["remaining"],dependencies=cfg["dependencies"],
              provisional_write=getattr(work,"semantic",None),presented=presented,
              decision=(phases.get("answer") or {}).get("answer_start"),
              stop=reason or native["stop"],thinking_stop=phases.get("thinking",{}).get("stop"),
              native=native)
    return part


def seal(log,work,native,reason,delivered):
    part = segment(work,native,reason,delivered)
    return attachment(log.db,canonical(part).encode())


def verify_segment(db,entry,request,link):
    """Reconstruct the native receipt from the journal, with no decoder."""
    from types import SimpleNamespace
    from .middle_service import packet
    def read(key):
        return json.loads(materialize(db,key))
    context = request["context"]
    config = read(context["material"])
    memory = read(context["numeric"])
    expected = packet(context["middle"],digest(context["resident"]),config)
    if (memory!=expected or config["version"]!=context["middle"]
            or config["when"]!=context["when"] or config["episode"]["activity"]!=context["activity"]):
        raise ValueError("unbound numerical input")
    verify_prior(db,config,request["prompt"])
    part = read(entry["reasoning"])
    work = SimpleNamespace(uid=entry["turn"],text=request["prompt"],binding=link,
               snapshot=context,asked=entry["asked"],neural=memory,middle=config,
               semantic=entry.get("semantic_ref"))
    raw = part["native"]
    proof = segment(work,None if raw.get("missing") else raw,part["stop"],entry["delivered"])
    if digest(proof)!=digest(part):
        raise ValueError("native receipt changed on replay")
    if part["provisional_write"]:
        final = read(part["provisional_write"])
        p = raw["phases"]["answer"]
        expected_tokens = [len(p["input"]),len(p["sampled"])]
        result = entry["result"]
        if (result["tokens"]!=expected_tokens or result.get("answer_start")!=part["decision"]
                or final["read"]!=memory["seal"] or final["prompt"]!=digest(work.text)
                or final["matrix"]!=raw["matrix"] or final["version"]!=config["version"]
                or final["bank"]!=part["bank"] or final["steps"]!=p["steps"]
                or final["answer"]!=digest(materialize(db,entry["draft"]).decode())
                or final["seal"]!=digest({k:v for k,v in final.items() if k!="seal"})):
            raise ValueError("candidate computation and response differ")
    return part


def visible_text(event,x,log=None):
    if event.speaker==witnesses.VERSION:
        v = x["event"]
        if v["value"].get("withdrawn"):
            return None
        return "外部报告 "+str(v["source"])+" "+(v["value"].get("text") or canonical(v["value"]))
    if event.speaker==a.REPORT:
        if x["result"].get("feedback")=="stream/1" and x["status"]=="confirmed":
            return None
        s = x["result"].get("sequence")
        if s:
            return canonical(dict(回执=x["status"],工具=x["tool"],执行进度={
                 k:s[k] for k in ("confirmed","unknown","unsent","reason","lifecycle") if k in s}))
        return canonical(dict(回执=x["status"],工具=x["tool"],观测=ep.summary(x,320)))
    if event.speaker==a.INNER:
        review = (x.get("attention") or {}).get("hearing")
        if review and review!="requested":
            return canonical(dict(原声复查未开始=review))
    if event.speaker==a.LANGUAGE:
        if x["kind"]=="auditory_review":
            if x["status"]!="reviewed":
                return canonical(dict(原声复查未取得新读数=x["status"]))
            sample = log.read(x["source"])
            heard = log.read(x["reading"])
            if (heard["kind"]!="inspection" or heard["effect"]!=x["review"]
                    or log.read(x["author"])["attention"]["review"]!=x["review"]
                    or any(heard[k]!=sample[k] for k in
                           ("capture_source","channel","start","end","captured"))):
                raise ValueError("unmatched auditory review")
            return canonical(dict(原声复查_同一区间并非新声音=heard["text"],时间=sample["captured"],
                                  未核实说话人及内容=True))
        if x["kind"]=="intention":
            detail = ""
            if log is not None:
                q = read_blob(log,x["proposal"])
                detail = (" 拟议类别 "+str(q["request"].get("tool",""))+" "+
                          str(q["args"].get("action") or "")+"，未获得任何执行结果。")
            return "保存了一次没有派发的意向。"+str(x.get("activity") or "")+detail
        if x["kind"]=="end" and x["status"] in ("interrupted","rejected","unissued","cancelled"):
            return canonical(dict(先前一轮=x["status"],原因=x.get("reason")))
        return None
    if event.speaker=="perception/1" and x.get("kind")=="transcript":
        return operations.readable(event)
    if event.speaker in (a.MEMORY,a.SOURCE):
        return operations.readable(event)
    if event.speaker==reappraisal.REVISION or event.speaker=="epistemic/1" and x["kind"]=="revision":
        return "修订 "+canonical({k:v for k,v in x.items() if k not in ("proof","evidence")})
    if event.speaker==reappraisal.VERSION and x.get("corrects"):
        return "新解释，仍待核实 "+x["text"]
    return None


def protected(text):
    return (text.replace("<|","＜｜").replace("<think>","＜think＞")
            .replace("</think>","＜/think＞"))


class Projection:
    """Disposable index. A Journal replay derives the same live frontiers."""
    def __init__(self,legacy=None,*,implicit=None):
        self.implicit = implicit
        self.legacy = (legacy or {}).get("entries",{})
        self.at = 0
        self.episodes = {}
        self.open = {}
        self.contacts = {}
        self.premises = {}
        self.pending = OrderedDict()
        self.total,self.dropped = Counter(),Counter()

    def episode(self,key):
        return self.episodes.setdefault(key,ep.ReasoningEpisode(key))

    def receive(self,event,x,activity,log=None):
        text = visible_text(event,x,log)
        if not text:
            return
        s = event.speaker
        level = (6 if event.cuts or s in (reappraisal.VERSION,reappraisal.REVISION,"epistemic/1")
                  else 5 if s==witnesses.VERSION or s==a.REPORT and x["status"]=="unknown"
                              or x.get("kind")=="auditory_review"
                  else 4 if s in (a.SOURCE,a.REPORT) else 3 if x.get("kind")=="intention" else 2)
        d = ep.PendingDelta(event.uid,digest(event.content),s,event.happened,len(text),level,activity)
        self.pending[event.uid] = d
        if len(self.pending)>LIMIT:
            uid = min(self.pending,key=lambda k:(
                      self.pending[k].status not in ("superseded","irrelevant","adopted"),
                      self.pending[k].priority,self.pending[k].at))
            self.dropped[self.pending.pop(uid).scope] += 1

    def thought(self,log,event,row,key):
        episode = self.episode(key)
        charge = dict(us=max(0,row["delivered"]-row["asked"]),plans=1)
        mode,text = "records-only",""
        parents = ()
        version = (row.get("service") or {}).get("revision") or "prior"
        blob = row.get("reasoning")
        stop = row.get("cancelled") or "prior"
        if blob:
            part = read_blob(log,blob)
            if (part["version"]!=VERSION or part["turn"]!=row["turn"] or part["activity"]!=key
                    or part["parent"]!=episode.latest or part["episode"]!=digest(["episode",key])):
                raise ValueError("incompatible cognitive branch")
            charge,version,stop = part["cost"],part["model"],part["stop"]
            if (part["cumulative"]!=dict(episode.cost+Counter(charge)) or
                    part["lifetime"]!=dict(self.total+Counter(charge))):
                raise ValueError("inconsistent cumulative effort")
            if part.get("thinking_stop")=="allowance":
                stop = "thinking-allowance/"+stop
            mode = "retained-span"
            p = part["native"]["phases"].get("thinking",{})
            text = p.get("text","")
            if text and not p.get("retained"):
                raise ValueError("unbound previous thought")
            if not text:
                mode = "records-only"
            parents = tuple(part["dependencies"])
            if self.implicit:
                self.premises[row["turn"]] = parents
            for proof in part["presented"]:
                d = self.pending.get(proof["uid"])
                if d and proof["kind"]=="delta":
                    d.present(proof["version"],proof["range"])
                    self.contacts.setdefault(row["turn"],{})[d.uid] = tuple(proof["range"])
                    if self.implicit and d.scope in (witnesses.VERSION,a.SOURCE,"perception/1"):
                        # Bind just the portion that actually reached the model.
                        # Neither an unopened document nor a recalled quote counts.
                        from .associative import parts
                        source = log.history.read(d.uid)
                        raw = visible_text(source,json.loads(source.content),log)
                        first,last = proof["range"]
                        if (not raw or not 0<=first<last<=len(raw)
                                or digest(source.content)!=proof["version"]):
                            raise ValueError("unbound external exposure")
                        self.implicit.observe(parts(d.uid,event.happened,row["turn"],
                                "exposure",raw[first:last],(event.uid,)))
        elif row["turn"] in self.legacy:
            old = self.legacy[row["turn"]]
            if old["uid"]!=event.uid or row.get("draft")!=old["final"]:
                raise ValueError("wrong historical segment")
            mode,text,version = old["mode"],old["text"],old["revision"]
            charge["thinking"] = old["boundary"]["generated"]
            stop = "natural" if old["boundary"]["closed"] else "allowance"
            parents = tuple(old["dependencies"])
        elif row["result"].get("deliberation"):
            charge["thinking"] = row["result"]["deliberation"]["generated"]
        if "answer" not in charge:
            charge["answer"] = (row["result"].get("tokens") or [0,0])[1]
        segment = ep.ThoughtSegment(event.uid,row["turn"],key,episode.latest,event.happened,
                                     mode,stop,parents,blob,text,version,charge)
        episode.advance(segment)
        if self.implicit and text:
            from .associative import parts
            self.implicit.observe(parts(event.uid,event.happened,row["turn"],"thought",text,parents))
        self.total.update(charge)

    def sync(self,log,through=None):
        h = log.history
        end = h.version if through is None else through
        if not self.at<=end<=h.version:
            raise ValueError("bad input frontier")
        keep = (a.LANGUAGE,a.VERSION,a.ACTOR,a.INNER,a.REPORT,a.MEMORY,a.SOURCE,
                reappraisal.VERSION,reappraisal.REVISION,witnesses.VERSION,"epistemic/1","perception/1")
        for i in range(self.at,end):
            event = h.events[i]
            self.at = i+1
            for cut in event.cuts:
                if cut.from_time is None or cut.from_time<=event.happened:
                    for k,d in self.pending.items():
                        if cut.origin in h.lineage[k]:
                            d.mark("superseded")
            s = event.speaker
            if s not in keep:
                continue
            x = json.loads(event.content)
            key = x.get("activity") or self.open.get(x.get("turn"))
            if s==a.VERSION:
                ep0 = self.episode(x["id"])
                ep0.issue = x.get("question") or x.get("goal")
                ep0.work = {k:x[k] for k in ("goal","next","question","phase","alternative",
                                          "commitment","resume_when","reason","revision") if x.get(k)}
            if s==a.LANGUAGE:
                if x["kind"]=="started":
                    self.open[event.uid] = key
                elif x["kind"]=="inference" and x["op"]=="plan":
                    self.thought(log,event,x,key)
                elif (self.implicit and x["kind"]=="inference" and x["op"]=="associate"
                      and x.get("association")):
                    evidence = read_blob(log,x["association"])
                    if digest(evidence)!=x["response"]:
                        raise ValueError("changed association receipt")
                    if evidence["version"]==self.implicit.version:
                        self.implicit.accept(evidence)
                elif x["kind"]=="end":
                    self.open.pop(x["turn"],None)
                    self.contacts.pop(x["turn"],None)
                    self.premises.pop(x["turn"],None)
            if s in (a.INNER,a.ACTOR):
                if self.implicit:
                    from .associative import authored
                    self.implicit.observe(authored(event.uid,event.happened,x,
                                          self.premises.get(x["turn"],())))
                for uid,mark in x.get("uptake",{}).items():
                    d = self.pending.get(uid)
                    if d:
                        part = self.contacts.get(x["turn"],{}).get(uid)
                        if not part:
                            raise ValueError("uptake outside this turn's verified input")
                        d.mark(mark,x["request"].get("resume_when"),part=part)
                if s==a.ACTOR:
                    self.episode(key).in_flight[event.uid] = x["planned"]
            if s==a.REPORT:
                order = log.read(x["order"])
                key = order.get("activity")
                if self.implicit:
                    from .associative import outcome
                    self.implicit.observe(outcome(event.uid,event.happened,order["turn"],x))
                self.episode(key).in_flight.pop(x["order"],None)
            self.receive(event,x,key,log)
        return self

    def offer(self,log,snap,*,limit=8):
        """One range per item. Deferral retains an explicit way back in."""
        h,now = log.history,snap["when"]
        key = snap["activity"]
        triggers = set(snap["trigger"]["refs"])
        ids = set(snap["refs"].values())|triggers
        current = self.episode(key)
        if current.thought:
            ids.update(current.thought.premise)
        def rank(d):
            unseen = d.covered()<d.extent
            return (d.priority>=6 and unseen,d.uid in triggers and unseen,
                    d.priority>=5 and unseen,d.activity==key and key is not None and unseen,
                    d.uid in ids and unseen,unseen,d.activity==key,d.priority,d.at)
        ready = []
        for d in self.pending.values():
            if d.at>now or d.status in ("irrelevant","superseded"):
                continue
            r = h.available(d.uid,now,known=snap["history"])
            if not r:
                if d.uid in h.positions and h.positions[d.uid]<snap["history"]:
                    d.mark("superseded")
                continue
            if r.speaker==witnesses.VERSION and json.loads(r.content)["event"]["at"]*1000000>now:
                continue
            bounds = d.next_range(d.uid in ids,key is not None and key==d.activity)
            if bounds:
                ready.append((d,bounds))
        out = []
        for d,bounds in sorted(ready,key=lambda v:rank(v[0]),reverse=True)[:limit]:
            r = h.read(d.uid)
            text = visible_text(r,json.loads(r.content),log)
            if d.version!=digest(r.content) or len(text)!=d.extent:
                raise ValueError("changed item projection")
            out.append((d,bounds,text[slice(*bounds)]))
        return out
