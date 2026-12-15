"""Read tentative pointers from already received observations, without asserting their truth.

An observation may establish a finite, locally exhaustive set of alternatives
and still say nothing about WHICH one holds. Uncertainty about the statement
uses the declared base distribution, only within that observation's scope.
"""
from dataclasses import asdict,dataclass
import json
import math

from .basis import Atom,Record,literal,name,timepoint
from .reference import Query


def check_mass(values,n):
    if (len(values)!=n or any(type(x) not in (int,float) or not math.isfinite(x)
                               or not 0<=x<=1 for x in values)
            or not math.isclose(math.fsum(values),1.,abs_tol=1.e-6)):
        raise ValueError("a distribution over the registered alternatives is required")


@dataclass(frozen=True)
class Scope:
    names: tuple[str,...]
    options: tuple[Atom,...]
    at: int
    base: tuple[float,...]

    def __post_init__(self):
        timepoint(self.at)
        n = len(self.names)
        if (not 1<=n<=12 or len(set(self.names))!=n or len(self.options)!=n
                or len(set(self.options))!=n):
            raise ValueError("distinct alternatives required")
        for label,atom in zip(self.names,self.options):
            name(label)
            if not isinstance(atom,Atom) or atom.mode!="description" or atom.opposite() in self.options:
                raise ValueError("distinct descriptive alternatives only")
        check_mass(self.base,n)

    def encode(self):
        return json.dumps(dict(**asdict(self),exclusive_complete=True),ensure_ascii=False,
                          separators=(",",":"),sort_keys=True,allow_nan=False)

    @classmethod
    def parse(cls,text):
        row = json.loads(text)
        if type(row)!=dict or set(row)!={"names","options","base","at","exclusive_complete"}:
            raise ValueError("a finite observation scope is required")
        if row["exclusive_complete"] is not True or any(type(row[k])!=list for k in ("names","options","base")):
            raise ValueError("cannot silently exclude unregistered alternatives")
        return cls(tuple(row["names"]),tuple(map(literal,row["options"])),row["at"],tuple(row["base"]))


@dataclass(frozen=True)
class Reading:
    report: str
    inventory: str
    question: str
    model: str
    key: str
    scores: tuple[float,...]

    def record(self,uid,now):
        return Record(uid,uid,timepoint(now),("self",),"derived",
                      json.dumps(asdict(self),sort_keys=True,ensure_ascii=False,allow_nan=False),
                      based_on=(self.report,self.inventory),speaker=self.model)

    def weights(self,scope):
        check_mass(self.scores,len(scope.names)+1)
        return tuple(v+self.scores[-1]*b for v,b in zip(self.scores,scope.base))


def request(history,report,inventory,question):
    # Read the registry at the world time for which the competing claims apply.
    register = history.read(name(inventory))
    if register is None or register.kind not in ("observation","receipt"):
        raise ValueError("an observed register is required")
    scope = Scope.parse(register.content)
    source = history.available(name(report),scope.at)
    if (source is None or source.kind not in ("observation","receipt","report")
            or history.available(inventory,scope.at) is None or report==inventory):
        raise ValueError("inaccessible or withdrawn input")
    return scope,Query(scope.names,source.content,question)


def interpret(history,reader,report,inventory,question):
    if reader is None:
        raise ValueError("reading weights required")
    scope,q = request(history,report,inventory,question)
    scores = tuple(reader(q))
    check_mass(scores,len(scope.names)+1)
    return Reading(report,inventory,question,name(reader.revision),q.key(),scores)


def restore(history,uid,reader):
    """Validate the read against its immutable parents. No fabricated logit is accepted."""
    entry = history.read(name(uid))
    if entry is None or entry.kind!="derived" or entry.reasons:
        raise ValueError("a visible tentative interpretation is required")
    data = json.loads(entry.content)
    if type(data)!=dict or not all(k in data for k in ("report","inventory","question")):
        raise ValueError("incorrect interpretation")
    reading = interpret(history,reader,data["report"],data["inventory"],data["question"])
    scope,_ = request(history,reading.report,reading.inventory,reading.question)
    if entry!=reading.record(uid,entry.happened) or history.available(uid,scope.at) is None:
        raise ValueError("stale or unverified interpretation")
    return scope,reading
