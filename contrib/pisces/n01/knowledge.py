"""Versioned grounds for the existing theory notebook, projected from Journal.

Claims are attributed propositions. A support is one conjunction. Separate
supports are alternatives; duplicate source roots give no extra witness.
There is no closed-world negation, inferred authority or truth by majority.
"""
from collections import defaultdict
from dataclasses import dataclass,asdict
import json

from . import activities as a
from .basis import Cut,Record
from .conjecture import digest,canonical

VERSION = "epistemic/1"
BRANCHES = ("actual","hypothesis","counterfactual")
REVISIONS = ("world_changed","misread","withdraw")
GUIDE = ("可选的认识记录。claim 填 subject、relation、object，可用 holder、negated、condition、"
         "branch、concept、question。外层 refs 引用依据。support 可为当前命题 target 追加一组依据，"
         "needs 是所依赖的命题。revision 写 target、mode 和 reason。world_changed 表示后来变化，"
         "misread 表示当时解释有误，withdraw 撤回一组论证。不能用自己的猜测自证。")


@dataclass(frozen=True)
class Evidence:
    uid: str
    event_version: str
    source: str
    observed: int
    roots: tuple
    scope: str
    operator: str|None

    @classmethod
    def from_record(cls,h,r):
        if r.kind in ("proposal","assumption") or r.speaker in (
                VERSION,a.INNER,a.ACTOR,a.MEMORY,a.LANGUAGE,a.VERSION,a.CONTROL,
                "personal-reading/1","theory-graph/1","semantic-prediction/1",
                "personal-revision/1","resident-revision/1") or (
                r.kind=="derived" and r.speaker not in ("perception/1","sensory-inference/1",
                    "reduced-pixels/1","visual-state/2","sensory-stream/1",a.SOURCE)):
            raise ValueError("use an actual observation, or name earlier claims as needs")
        who = None
        scope = "attributed" if r.kind=="report" else "measurement"
        if r.speaker==a.REPORT:
            data = json.loads(r.content)
            scope = "device-"+data["status"]
            who = data.get("source")
        if r.speaker=="visible-ledger/1":
            event = json.loads(r.content)["event"]
            if event["value"].get("withdrawn"):
                raise ValueError("the report was retracted")
            who = event["source"]
        return cls(r.uid,digest(asdict(r)),r.speaker,r.happened,
                   tuple(sorted(h.roots[r.uid])),scope,who)


@dataclass(frozen=True)
class Claim:
    subject: str
    relation: str
    object: str
    holder: str = "self"
    negated: bool = False
    condition: str = ""
    branch: str = "actual"
    concept: str = ""
    question: str = ""

    def __post_init__(self):
        if (self.branch not in BRANCHES or type(self.negated)!=bool or
                not all((self.subject,self.relation,self.object,self.holder))):
            raise ValueError("incomplete or ambiguous proposition")
        for key,value in asdict(self).items():
            if key!="negated" and (type(value)!=str or len(value)>180 or "<|" in value
                                         or value and not value.strip()):
                raise ValueError("invalid bounded claim")

    def scope(self):
        return digest([self.subject,self.relation,self.object,self.holder,
                       self.condition,self.branch,self.concept])


@dataclass(frozen=True)
class Support:
    target: str
    evidence: tuple
    needs: tuple


@dataclass(frozen=True)
class Revision:
    target: str
    mode: str
    reason: str
    evidence: tuple


def record(kind,author,when,fields,*,parents=(),cuts=()):
    body = dict(kind=kind,author=author,when=when,data=asdict(fields))
    uid = "belief:"+digest(body)
    return Record(uid,uid,when,("self",),"derived" if parents else "receipt",canonical(body),
                  speaker=VERSION,based_on=tuple(dict.fromkeys(parents)),cuts=tuple(cuts))


def grammar(snap,common,obj,choice):
    text = dict(type="string")
    items = dict(subject=text,relation=text,object=text,holder=text,negated=dict(type="boolean"),
                 condition=text,branch=choice(BRANCHES),question=text)
    existing = [k for k,v in snap.get("theories",{}).items() if v["类型"]=="concept"]
    if existing:
        items["concept"] = choice(existing)
    parts = [obj(dict(**common,claim=obj(items,("subject","relation","object"))),("claim",))]
    names = list(snap.get("knowledge",{}))
    if names:
        need = obj(dict(target=choice(names),needs=dict(type="array",items=choice(names))),("target",))
        amend = obj(dict(target=choice(names+list(snap["arguments"])),mode=choice(REVISIONS),
                    reason=text),("target","mode","reason"))
        parts.extend((obj(dict(**common,support=need),("support",)),
                      obj(dict(**common,revision=amend),("revision",))))
    return parts


class Index:
    def __init__(self):
        self.claims = {}
        self.supports = {}
        self.against = defaultdict(list)
        self.arguments = defaultdict(list)
        self.revisions = defaultdict(list)
        self.authors = {}
        self.since = {}
        self.labels = {}

    def accept(self,h,r):
        v = json.loads(r.content)
        data = v["data"]
        uid = r.uid
        author = h.read(v["author"],known=h.positions[uid])
        if (uid!="belief:"+digest(v) or v["when"]!=r.happened or uid in self.since
                or not author or author.speaker!=a.INNER):
            raise ValueError("altered epistemic record")
        self.since[uid] = r.happened
        self.authors[uid] = v["author"]
        self.labels[uid] = "k"+str(h.positions[uid]+1)
        if v["kind"]=="claim":
            c = Claim(**data)
            self.claims[uid] = c
            self.against[c.scope()].append(uid)
        elif v["kind"]=="support":
            ev = tuple(Evidence(**dict(e,roots=tuple(e["roots"]))) for e in data["evidence"])
            p = Support(data["target"],ev,tuple(data["needs"]))
            if (not (ev or p.needs) or p.target not in self.claims
                    or any(k not in self.claims or p.target==k or
                           self.claims[k].branch!=self.claims[p.target].branch for k in p.needs)):
                raise ValueError("unbound proof")
            if tuple(dict.fromkeys([p.target,*(e.uid for e in ev),*p.needs]))!=r.based_on:
                raise ValueError("support changed")
            if any(Evidence.from_record(h,h.read(e.uid))!=e for e in ev):
                raise ValueError("unbound evidence")
            self.supports[uid] = p
            self.arguments[p.target].append(uid)
        elif v["kind"]=="revision":
            ev = tuple(Evidence(**dict(e,roots=tuple(e["roots"]))) for e in data["evidence"])
            rev = Revision(**dict(data,evidence=ev))
            since = r.happened if rev.mode=="world_changed" else None
            if (rev.mode not in REVISIONS or r.cuts!=(Cut(rev.target,since),)
                    or rev.target not in (self.supports if rev.mode=="withdraw" else self.claims)
                    or any(Evidence.from_record(h,h.read(e.uid))!=e for e in ev)):
                raise ValueError("bad retirement boundary")
            self.revisions[rev.target].append((uid,rev))
        else:
            raise ValueError("unrecognised epistemic payload")

    def proofs(self,h,uid,at,trail=(),memo=None):
        """Return one root set per surviving argument, not a Cartesian ATMS."""
        memo = {} if memo is None else memo
        if uid in trail or len(trail)>48 or self.since[uid]>at or not h.available(uid,at):
            return {}
        if uid in memo:
            return memo[uid]
        c = self.claims[uid]
        if c.concept and not h.available(c.concept,at):
            return {}
        out = {}
        for sid in self.arguments[uid]:
            if self.since[sid]>at or not h.available(sid,at):
                continue
            p = self.supports[sid]
            roots = {z for x in p.evidence for z in x.roots}
            basis = {uid,sid,*(e.uid for e in p.evidence)}
            if c.concept:
                basis.add(c.concept)
            for k in p.needs:
                if self.claims[k].branch!=c.branch:
                    break
                alternatives = self.proofs(h,k,at,(*trail,uid),memo)
                base = self.claims[k]
                rivals = self.against[base.scope()]
                if not alternatives or any(self.claims[v].negated!=base.negated and
                        self.proofs(h,v,at,(*trail,uid,k),memo) for v in rivals):
                    # An unresolved premise cannot silently certify a child.
                    break
                r,b = next(iter(alternatives.values()))
                roots.update(r)
                basis.update(b)
            else:
                if roots:
                    out[sid] = (frozenset(roots),frozenset(basis))
        memo[uid] = out
        return out

    def current(self,h,uid,at):
        c = self.claims[uid]
        proofs = self.proofs(h,uid,at)
        rivals = [k for k in self.against[c.scope()]
                  if self.claims[k].negated!=c.negated and self.proofs(h,k,at)]
        status = "open"
        if self.since[uid]>at or not h.available(uid,at):
            status = "retired"
        elif proofs:
            status = "contested" if rivals else "grounded" if c.branch=="actual" else c.branch
        elif self.arguments[uid]:
            status = "recheck"
        distinct,covered = [],set()
        for roots,_ in sorted(proofs.values(),key=lambda z:len(z[0])):
            if not covered.intersection(roots):
                distinct.append(sorted(roots))
                covered.update(roots)
        # Bind the actual support paths; preserve alternatives even when they
        # share a root. Do not equate loss of one proof with loss of a claim.
        paths = {k:sorted(v[1]) for k,v in proofs.items()}
        until = next((self.since[k] for k,r in self.revisions[uid] if r.mode=="world_changed"),None)
        return dict(status=status,proofs=paths,independent=len(distinct),
                    roots=distinct,rivals=rivals,since=self.since[uid],until=until)

    def offer(self,h,snap,limit=4):
        now = snap["when"]
        chosen,arguments,keys = {},{},{}
        refs,grounds = snap["refs"],[]
        sources = set(refs.values())
        def priority(uid):
            direct = any(any(e.uid in sources for e in self.supports[sid].evidence)
                         for sid in self.arguments[uid])
            return direct,self.since[uid]
        for uid in sorted(self.claims,key=priority,reverse=True):
            info = self.current(h,uid,now)
            if info["status"]=="retired":
                continue
            k = self.labels[uid]
            refs[k] = uid
            grounds.append(uid)
            names = []
            for sid,proof in list(info["proofs"].items())[:4]:
                arg = self.labels[sid]
                arguments[arg] = sid
                names.append(arg)
                grounds.extend(proof)
            keys[uid] = digest(info)
            chosen[k] = dict(命题=asdict(self.claims[uid]),状态=info["status"],
                     有效起点=info["since"],独立依据下限=info["independent"],论证=names,
                     相反依据=[self.labels[v] for v in info["rivals"]][:4],
                     依据范围={self.labels[v]:sorted({e.scope for e in self.supports[v].evidence})
                             for v in list(info["proofs"])[:4]})
            if len(chosen)>=limit:
                break
        snap.update(knowledge=chosen,arguments=arguments,beliefs=keys,
                    premises=list(dict.fromkeys(grounds)))

    def valid(self,h,keys,when):
        return all(k in self.claims and digest(self.current(h,k,when))==v for k,v in keys.items())

    def draft(self,h,request,snap,author,at):
        keys = [k for k in ("claim","support","revision") if k in request]
        if len(keys)!=1 or request.get("tool") or request.get("corrects"):
            raise ValueError("one cognitive update, no dispatch")
        kind = keys[0]
        body = request[kind]
        if type(body)!=dict:
            raise ValueError("invalid epistemic proposal")
        if not self.valid(h,snap.get("beliefs",{}),at):
            raise ValueError("a support changed while reasoning")
        citations = list(dict.fromkeys(a.reference(k,snap) for k in request.get("refs",())))
        def evidence(uid):
            r = h.available(uid,at,known=snap["history"])
            if (not r or r.happened>snap["when"] or not h.available(uid,at)
                    or r.speaker=="visible-ledger/1" and
                        json.loads(r.content)["event"]["at"]*1_000_000>snap["when"]):
                raise ValueError("unavailable evidence")
            return Evidence.from_record(h,r)
        if len(citations)>8:
            raise ValueError("narrow this argument")
        anchors = tuple(evidence(u) for u in citations)
        def resolve(k):
            if k not in snap["knowledge"]:
                raise ValueError("unseen proposition")
            return snap["refs"][k]
        records = []
        needs = ()
        if kind=="claim":
            parts = dict(body)
            if parts.get("concept"):
                label = parts["concept"]
                if snap.get("theories",{}).get(label,{}).get("类型")!="concept":
                    raise ValueError("unknown concept version")
                parts["concept"] = snap["refs"][label]
            p = record("claim",author,at,Claim(**parts))
            records.append(p)
            target = p.uid
        elif kind=="revision":
            mode = body["mode"]
            reason = body["reason"]
            if (mode not in REVISIONS or set(body)!={"mode","reason","target"}
                    or not isinstance(reason,str) or not 1<=len(reason.strip())<=240):
                raise ValueError("missing basis for revision")
            if mode=="withdraw":
                target = snap["arguments"][body["target"]]
            else:
                target = resolve(body["target"])
            if not h.available(target,at):
                raise ValueError("already retired")
            since = at if mode=="world_changed" else None
            rev = Revision(target,mode,reason,anchors)
            proposal = record(kind,author,at,rev,cuts=[Cut(target,since)])
            h.commit(proposal)
            return (proposal,)
        else:
            target = resolve(body["target"])
            if set(body)-{"target","needs"} or type(body.get("needs",[]))!=list:
                raise ValueError("unrecognised support")
            needs = tuple(dict.fromkeys(resolve(k) for k in body.get("needs",[])))
            if len(needs)>6 or not (anchors or needs):
                raise ValueError("empty or unwieldy support")
            seen,todo = set(),list(needs)
            while todo:
                u = todo.pop()
                if u==target:
                    raise ValueError("circular argument")
                if u in seen:
                    continue
                seen.add(u)
                if self.claims[u].branch!=self.claims[target].branch:
                    raise ValueError("branches do not corroborate each other")
                todo.extend(n for sid in self.arguments[u] for n in self.supports[sid].needs)
        if anchors or needs:
            support = Support(target,anchors,needs)
            records.append(record("support",author,at,support,parents=[target,*citations,*needs]))
        check = h
        for r in records:
            check = check.commit(r)
        return tuple(records)
