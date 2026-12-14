"""Finite joint queries. All questions project the same possible futures.

Missing observations produce probability bounds. Projection never changes a
forecast. An unrecognized event is different from a supported event of mass 0.
"""
from dataclasses import dataclass
from itertools import product
import math


@dataclass(frozen=True)
class Bounds:
    status: str
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class Joint:
    variables: tuple[str,...]
    rows: tuple[tuple[float,tuple[bool | None,...]],...]

    def __post_init__(self):
        if (not 1<=len(self.variables)<=12 or len(set(self.variables))!=len(self.variables)
                or not all(type(k)==str and 0<len(k)<=128 for k in self.variables)):
            raise ValueError("a finite, distinct joint vocabulary is required")
        if not 1<=len(self.rows)<=4096:
            raise ValueError("bounded joint law required")
        for mass,values in self.rows:
            if (not math.isfinite(mass) or mass<0 or len(values)!=len(self.variables)
                    or any(v is not None and type(v)!=bool for v in values)):
                raise ValueError("invalid partial scenario")
        if not math.isclose(math.fsum(m for m,_ in self.rows),1.,abs_tol=1.e-6):
            raise ValueError("state the uncovered mass, do not silently normalize it away")

    def compile(self,expression):
        """Compile an event to a truth table over a *shared* assignment."""
        count = 0
        def translate(q,depth):
            nonlocal count
            count += 1
            if depth>16 or count>96:
                raise OverflowError
            if type(q)==str:
                if q not in self.variables:
                    raise KeyError(q)
                i = self.variables.index(q)
                return lambda v:v[i]
            if type(q) not in (tuple,list) or not 2<=len(q)<=17:
                raise KeyError("expression")
            op,*args = q
            children = [translate(x,depth+1) for x in args]
            if op=="not" and len(children)==1:
                return lambda v:not children[0](v)
            if op=="any":
                return lambda v:any(f(v) for f in children)
            if op=="all":
                return lambda v:all(f(v) for f in children)
            raise KeyError("operator")
        return translate(expression,0)

    def ask(self,query,given=None,*,budget=8192):
        try:
            event = self.compile(query)
            condition = self.compile(given) if given is not None else lambda v:True
        except KeyError:
            return Bounds("unsupported")
        except OverflowError:
            return Bounds("exhausted")
        forced_yes,forced_no,possible_yes,possible_no = [],[],[],[]
        remaining = budget
        for weight,values in self.rows:
            if not weight:
                continue
            remaining -= 2**values.count(None)
            if remaining<0:
                return Bounds("exhausted")
            flags = set()
            for version in product(*[(v,) if v is not None else (True,False) for v in values]):
                flags.add(event(version) if condition(version) else None)
            if True in flags:
                possible_yes.append(weight)
                if len(flags)==1:
                    forced_yes.append(weight)
            if False in flags:
                possible_no.append(weight)
                if len(flags)==1:
                    forced_no.append(weight)
        yes,no = math.fsum(forced_yes),math.fsum(forced_no)
        maybe_yes,maybe_no = math.fsum(possible_yes),math.fsum(possible_no)
        if not maybe_yes+maybe_no:
            return Bounds("undefined_condition")
        lower = yes/(yes+maybe_no) if maybe_no else 1.
        upper = maybe_yes/(maybe_yes+no) if maybe_yes else 0.
        return Bounds("exact" if lower==upper else "partial",lower,upper)

    def partition(self,expressions):
        """Reject overlaps and omissions even if a branch has no mass today."""
        if not 1<=len(expressions)<=20:
            raise ValueError("a finite partition is required")
        checks = [self.compile(x) for x in expressions]
        for values in product((False,True),repeat=len(self.variables)):
            if sum(f(values) for f in checks)!=1:
                raise ValueError("alternatives are not a partition")
        return tuple(self.ask(x) for x in expressions)


def sensory(prediction,indices):
    """An explicit local observation model, not a semantic event classifier.

    Conditional on one latent branch, use independent binary measurements
    with the network's activity probabilities. Mix over the branch only once.
    The training targets are soft local differences. Calibration is empirical.
    """
    if (len(prediction.motor)!=1 or not 1<=len(indices)<=8 or
            any(type(i)!=int or not 0<=i<prediction.activity.size(2) for i in indices)
            or len(set(indices))!=len(indices)):
        raise ValueError("one to eight distinct sampled points are required")
    weights = prediction.log_prior[0].double().exp().tolist()
    values = prediction.activity[0,:,list(indices)].double().sigmoid().tolist()
    rows = []
    for bits in product((False,True),repeat=len(indices)):
        mass = math.fsum(prob*math.prod(p if bit else 1-p for p,bit in zip(ps,bits))
                         for prob,ps in zip(weights,values))
        rows.append((mass,bits))
    return Joint(tuple(str(i) for i in indices),tuple(rows))


@dataclass(frozen=True)
class Window:
    """Coverage supplied by the instrument. A delayed report is not a second occurrence."""
    deadline: float
    happened: float | None
    received: float | None
    covered: bool
    reading: bool

    def status(self):
        for instant in (self.deadline,self.happened,self.received):
            if instant is not None and (not math.isfinite(instant) or instant<0):
                raise ValueError("invalid clock")
        if self.received is not None:
            if self.happened is not None and self.received<self.happened:
                raise ValueError("negative delivery time")
            return "arrived" if self.received<=self.deadline else "late"
        if not self.reading:
            return "missing"
        if not self.covered:
            return "uncovered"
        if self.happened is not None and self.happened<=self.deadline:
            return "no_receipt"
        return "absent_in_window"
