"""A bounded support index for one ordered history.

A root is an explicitly identified source *version*. Delivery, interpretation,
and the proposition being supported have different identities. Signed support
is neither a posterior probability nor proof that a report is true.
"""
from dataclasses import dataclass,field
from itertools import product
from .history_index import Index,Pages


def name(s):
    if type(s)!=str or not 1<=len(s)<=256 or not s.strip():
        raise ValueError("a bounded reference is required")
    return s


def timepoint(t):
    if type(t)!=int or not 0<=t<2**53:
        raise ValueError("invalid world time")
    return t


@dataclass(frozen=True,order=True)
class Atom:
    predicate: str
    arguments: tuple[str,...]
    positive: bool = True
    mode: str = "description"

    def __post_init__(self):
        name(self.predicate)
        name(self.mode)
        if type(self.arguments)!=tuple or not 1<=len(self.arguments)<=24 or type(self.positive)!=bool:
            raise ValueError("ground expression expected")
        for term in self.arguments:
            name(term)

    def opposite(self):
        return Atom(self.predicate,self.arguments,not self.positive,self.mode)


@dataclass(frozen=True)
class Support:
    """One interpretation of observations. Multiple Supports may warrant one Atom."""
    conclusion: Atom
    start: int
    end: int | None = None
    needs: tuple[Atom,...] = ()

    def __post_init__(self):
        timepoint(self.start)
        if self.end is not None and timepoint(self.end)<=self.start:
            raise ValueError("empty support interval")
        if (not isinstance(self.conclusion,Atom) or type(self.needs)!=tuple or len(self.needs)>8
                or not all(isinstance(n,Atom) for n in self.needs)):
            raise ValueError("invalid argument")


@dataclass(frozen=True)
class Cut:
    """Retire one provenance root. An effective boundary preserves its earlier applicability."""
    origin: str
    from_time: int | None = None

    def __post_init__(self):
        name(self.origin)
        if self.from_time is not None:
            timepoint(self.from_time)


@dataclass(frozen=True)
class Record:
    uid: str                    # this actual observation or derivation
    origin: str                 # one source version; reposts keep the same origin
    happened: int               # receipt or observation time
    audience: tuple[str,...]
    kind: str
    content: str = ""
    reasons: tuple[Support,...] = ()
    cuts: tuple[Cut,...] = ()
    based_on: tuple[str,...] = ()  # existing received IDs, no independent evidence
    speaker: str = "self"

    def __post_init__(self):
        for s in (self.uid,self.origin,self.speaker):
            name(s)
        timepoint(self.happened)
        if self.kind not in ("observation","report","receipt","proposal","derived","assumption"):
            raise ValueError("unsupported evidence mode")
        if type(self.content)!=str or len(self.content.encode())>8192:
            raise ValueError("store a bounded text or an exact content reference")
        for batch,cls in [(self.audience,str),(self.reasons,Support),(self.cuts,Cut),(self.based_on,str)]:
            if type(batch)!=tuple or len(batch)>64 or not all(isinstance(x,cls) for x in batch):
                raise ValueError("invalid collection")
        if not self.audience or len(set(self.audience))!=len(self.audience):
            raise ValueError("explicit observer identities required")
        for s in self.audience+self.based_on:
            name(s)
        if (self.kind=="derived")!=bool(self.based_on):
            raise ValueError("derived claims must cite their input records")
        if self.kind=="proposal" and (self.cuts or self.reasons):
            raise ValueError("proposals cannot certify themselves")
        if self.cuts and self.kind not in ("observation","report","receipt"):
            raise ValueError("a hypothetical or decoded belief is not a revision")


@dataclass(frozen=True)
class Answer:
    status: str
    supporting: tuple[tuple[str,...],...] = ()
    opposing: tuple[tuple[str,...],...] = ()
    steps: int = 0

    def accepted(self):
        return self.status=="supported"


class Limit(Exception):
    pass


@dataclass
class Budget:
    available: int
    spent: int = 0

    def use(self,n=1):
        self.spent += n
        if self.spent>self.available:
            raise Limit


def literal(value):
    if not isinstance(value,dict) or type(value.get("arguments")) not in (tuple,list):
        raise ValueError("a literal with ordered references is required")
    return Atom(**{**value,"arguments":tuple(value["arguments"])})


def parse(data):
    """Same bounded wire format for new, forwarded, inferred or corrected claims."""
    if (not isinstance(data,dict) or any(type(data.get(k,())) not in (tuple,list)
            for k in ("reasons","cuts","audience","based_on"))):
        raise ValueError("invalid event")
    items = []
    for entry in data.get("reasons",()):
        args = dict(entry)
        args["conclusion"] = literal(args["conclusion"])
        args["needs"] = tuple(map(literal,args.get("needs",())))
        items.append(Support(**args))
    return Record(**{**data,"reasons":tuple(items),"cuts":tuple(Cut(**v) for v in data.get("cuts",())),
                     "audience":tuple(data["audience"]),"based_on":tuple(data.get("based_on",()))})


@dataclass(frozen=True)
class History:
    """Disposable materialization of the trajectory. The recorded input remains authoritative."""
    events: Pages = field(default_factory=Pages)
    imagined: bool = False
    roots: Index = field(default_factory=Index,compare=False,repr=False)
    positions: Index = field(default_factory=Index,compare=False,repr=False)
    claims: Index = field(default_factory=Index,compare=False,repr=False)
    retired: Index = field(default_factory=Index,compare=False,repr=False)
    lineage: Index = field(default_factory=Index,compare=False,repr=False)

    @property
    def version(self):
        return len(self.events)

    def commit(self,event):
        if not isinstance(event,Record) or (event.kind=="assumption" and not self.imagined):
            raise ValueError("uncommittable evidence")
        if event.uid in self.positions:
            if self.events[self.positions[event.uid]]!=event:
                raise ValueError("ID reused with different contents")
            return self
        if any(p not in self.positions for p in event.based_on):
            raise ValueError("unknown evidence")
        if any(c.origin not in self.retired for c in event.cuts):
            raise ValueError("unknown source version")
        if self.imagined and event.kind!="assumption":
            raise ValueError("a branch cannot receive physical observations")
        dependencies = set()
        lineage = {event.origin}
        for parent in event.based_on:
            original = self.events[self.positions[parent]]
            if original.kind=="proposal" or not set(event.audience)<=set(original.audience):
                raise ValueError("unsupported evidence or broader disclosure")
            dependencies.update(self.roots[parent])
            lineage.update(self.lineage[parent])
        if not dependencies:
            dependencies.add(event.origin)
        if len(lineage)>128:
            raise ValueError("use a smaller evidentiary scope")
        if event.kind=="derived":
            # This identifier can be withdrawn but is never an additional independent source.
            if event.origin in self.retired:
                raise ValueError("a derivation needs its own reference")
        idx = self.version
        claims = self.claims
        for argument in event.reasons:
            literal = argument.conclusion
            claims = claims.assigned(literal,(*claims.get(literal,()),(idx,argument)))
        retired = self.retired
        if event.origin not in retired:
            retired = retired.assigned(event.origin,())
        for change in event.cuts:
            retired = retired.assigned(change.origin,(*retired[change.origin],(idx,change.from_time)))
        return History(self.events.extended(event),self.imagined,
                       self.roots.assigned(event.uid,frozenset(dependencies)),
                       self.positions.assigned(event.uid,idx),claims,retired,
                       self.lineage.assigned(event.uid,frozenset(lineage)))

    def imagine(self,assumption):
        if not isinstance(assumption,Record) or assumption.kind!="assumption":
            raise ValueError("explicit hypothetical required")
        branch = History(self.events,True,self.roots,self.positions,self.claims,self.retired,self.lineage)
        return branch.commit(assumption)

    def read(self,uid,who="self",known=None):
        """Historical occurrence, not present truth. Superseded reports remain readable."""
        if known is None:
            known = self.version
        if timepoint(known)>self.version:
            raise ValueError("future version")
        ix = self.positions.get(uid)
        if ix is None or ix>=known:
            return None
        record = self.events[ix]
        return record if who in record.audience else None

    def available(self,uid,at,who="self",known=None):
        """A visible occurrence whose entire derivation still applies at a world time."""
        timepoint(at)
        name(who)
        known = self.version if known is None else timepoint(known)
        source = self.read(uid,who,known)
        if source is None:
            return None
        for origin in self.lineage[uid]:
            for ix,since in self.retired[origin]:
                if ix<known and who in self.events[ix].audience and (since is None or since<=at):
                    return None
        return source

    def ask(self,atom,at,who="self",known=None,limit=4096):
        """Least supported closure over the relevant finite positive Horn fragment.

        Explicit negative literals are ground terms. Failure to derive a term
        is not a negation. Overlapping support paths are never added as masses.
        """
        if not isinstance(atom,Atom):
            return Answer("unsupported")
        timepoint(at)
        name(who)
        known = self.version if known is None else timepoint(known)
        if known>self.version or type(limit)!=int or not 0<=limit<=100000:
            raise ValueError("invalid knowledge horizon or cost")
        budget = Budget(limit)
        try:
            return self._resolve(atom,at,who,known,budget)
        except Limit:
            return Answer("exhausted",steps=limit)

    def _resolve(self,atom,at,who,known,budget):
        visible = {}
        def active(origin):
            if origin not in visible:
                visible[origin] = True
                for i,start in self.retired[origin]:
                    budget.use()
                    if i<known and who in self.events[i].audience and (start is None or at>=start):
                        visible[origin] = False
                        break
            return visible[origin]

        pending = [atom,atom.opposite()]
        relevant = {}
        while pending:
            key = pending.pop()
            if key in relevant:
                continue
            budget.use()
            rows = relevant[key] = []
            for i,why in self.claims.get(key,()):
                if i>=known:
                    break
                budget.use()
                source = self.events[i]
                if (who not in source.audience or at<why.start
                        or (why.end is not None and at>=why.end)):
                    continue
                roots = self.roots[source.uid]
                if not all(active(r) for r in sorted(self.lineage[source.uid])):
                    continue
                rows.append((why.needs,roots))
                pending.extend(why.needs)

        proofs = {key:set() for key in relevant}
        changed = True
        while changed:
            changed = False
            for key,rows in relevant.items():
                solutions = proofs[key]
                for premises,roots in rows:
                    budget.use()
                    for combination in product(*(tuple(proofs[n]) for n in premises)):
                        budget.use()
                        support = roots.union(*combination)
                        budget.use(len(solutions))
                        if any(s<=support for s in solutions):
                            continue
                        solutions.difference_update([s for s in solutions if support<s])
                        solutions.add(support)
                        changed = True
        def paths(key):
            return tuple(sorted(tuple(sorted(b)) for b in proofs[key]))
        plus,minus = paths(atom),paths(atom.opposite())
        status = ("unknown","supported","opposed","conflict")[bool(plus)+2*bool(minus)]
        return Answer(status,plus,minus,budget.spent)
