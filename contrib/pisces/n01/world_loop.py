"""One evidence owner for action-conditional prediction, planning and online correction.

The boundary emits permitted *proposals*, never mouse events. An offline referee
or a physical device supplies the sole authoritative receipt. Replaying the
trajectory calls only this owner, with no reference to any actuator.
"""
from dataclasses import asdict,dataclass,replace
from hashlib import sha256
import json
import math

import torch

from . import decision
from .basis import Atom,History,Record,Support,name,timepoint
from .world import Prediction


def fingerprint(t):
    x = t.detach().cpu().contiguous()
    return sha256(str((x.dtype,tuple(x.shape))).encode()+x.numpy().tobytes()).hexdigest()


def digest_state(state):
    return sha256("".join(fingerprint(v) if v is not None else "-"
                          for v in vars(state).values()).encode()).hexdigest()


@dataclass(frozen=True)
class Condition:
    literal: Atom
    at: int
    who: str = "self"

    def __post_init__(self):
        if not isinstance(self.literal,Atom):
            raise ValueError("ground premise required")
        name(self.who)
        timepoint(self.at)

    def check(self,history):
        return history.ask(self.literal,self.at,self.who)


@dataclass(frozen=True)
class Alternatives:
    """Views of the same history under exclusive local hypotheses."""
    reading: str
    at: int
    options: tuple[Atom,...]
    weights: tuple[float,...]
    conditional: tuple
    usage: tuple = ()

    def open(self,history):
        return (history.available(self.reading,self.at) is not None
                and all(history.ask(atom,self.at).status=="unknown" for atom in self.options))

    def mix(self,i):
        """Retain the full component law. Do not take a mean picture as an observation."""
        active = [(row[i],w) for row,w in zip(self.conditional,self.weights) if w>0]
        items = [p for p,_ in active]
        logp = torch.cat([p.log_prior+math.log(w) for p,w in active],1)
        def group(key):
            return torch.cat([getattr(item,key) for item in items],1)
        return Prediction(logp.log_softmax(1),group("activity"),group("center"),
                          group("scale"),items[0].motor)


@dataclass(frozen=True)
class QueryBasis:
    """Dependencies of a goal projection. They never change the predicted future."""
    at: int
    records: tuple[str,...]
    conditions: tuple[Condition,...]

    def changed(self,old,current):
        return (any(current.available(key,self.at) is None for key in self.records)
                or any(c.check(old)!=c.check(current) for c in self.conditions))


@dataclass(frozen=True)
class Proposal:
    ticket: str
    predictions: tuple
    horizon: float
    required: tuple[Condition,...]
    attribute: tuple[Condition,...]
    release: int | None = None
    alternatives: Alternatives | None = None
    query: QueryBasis | None = None


@dataclass(frozen=True)
class Transition:
    """One revisable action-effect attribution. Physical receipts themselves are immutable."""
    ticket: str
    attribution: tuple[Condition,...]
    motor: torch.Tensor
    horizon: float
    elapsed: float
    field: torch.Tensor
    reading: torch.Tensor
    mask: torch.Tensor


def credible(history,terms):
    return all(t.check(history).accepted() for t in terms)


def advance_head(head,record):
    payload = json.dumps(asdict(record),sort_keys=True,ensure_ascii=False,allow_nan=False)
    return sha256((head+payload).encode()).hexdigest()


class Loop:
    """Observation adapters may change. The update, hypothesis and action interface stay shared."""
    def __init__(self,net,revision,replay_limit=64):
        self.net = net
        self.revision = revision
        self.current = self.pending = None
        self.serial = self.received = 0
        self.history = History()
        self.head = "0"*64
        self.anchor = None
        self.suffix = ()
        self.attributions = ()
        self.rebuilt = 0
        self.stale = False
        self.background_prior = None
        self.observations = 0
        if type(replay_limit)!=int or not 0<=replay_limit<=256:
            raise ValueError("invalid replay allowance")
        self.replay_limit = replay_limit

    @property
    def version(self):
        return self.history.version

    def status(self):
        evidence = None if self.current is None else digest_state(self.current)
        p = self.pending
        retained = sum(v.numel()*v.element_size() for s in self.suffix for v in vars(s).values()
                       if isinstance(v,torch.Tensor))
        if self.anchor is not None:
            retained += sum(v.numel()*v.element_size() for v in vars(self.anchor).values() if v is not None)
        return dict(version=self.version,received=self.received,revision=self.revision,head=self.head,
                    rebuilt=self.rebuilt,stale=self.stale,replay_bytes=retained,
                    state=evidence,serial=self.serial,ticket=p.ticket if p else None,
                    release=p.release if p else None,storage=sum(
                        v.numel()*v.element_size() for v in vars(self.current).values()
                        if v is not None) if self.current is not None else 0)

    @staticmethod
    def validate(t):
        if not torch.isfinite(t).all():
            raise ValueError("nonfinite evidence")

    @torch.inference_mode()
    def begin(self,field):
        if self.current is not None or field.shape[0]!=1 or self.version:
            raise ValueError("one history per owner")
        self.validate(field)
        self.current = self.net.begin(field.clone())
        initial = Record("physical:0","physical:0",0,("self",),"observation",fingerprint(field))
        self.history = self.history.commit(initial)
        self.head = advance_head(self.head,initial)
        return self.status()

    @torch.inference_mode()
    def open_field(self,field,uid,at):
        """Start or re-anchor a camera after a recorded break, preserving prior evidence.

        Do not infer an action or train a transition across a period without
        observations. The previous sensor state remains in the trajectory.
        """
        if self.pending is not None or field.shape[0]!=1 or not uid.startswith("physical:anchor:"):
            raise ValueError("finish the previous exchange before reopening input")
        if self.history.read(uid) is not None:
            raise ValueError("reused camera anchor")
        self.validate(field)
        event = Record(uid,uid,at,("self",),"observation",fingerprint(field))
        new = self.net.begin(field.clone())
        self.history = self.history.commit(event)
        self.head = advance_head(self.head,event)
        self.current = new
        self.anchor = None
        self.suffix = self.attributions = ()
        self.stale = False
        return self.status()

    def contextualize(self,event):
        """Language and internal measurements can precede the first visual frame."""
        if self.current is not None:
            return self.commit(event)
        if (event.uid.startswith("physical:") or event.origin.startswith("physical:") or
                any(c.origin.startswith("physical:") for c in event.cuts)):
            raise ValueError("reserved receipt namespace")
        old = self.history
        self.history = old.commit(event)
        if self.history is not old:
            self.head = advance_head(self.head,event)
        return self.status()

    def retire_passive(self,ticket,uid,at):
        """Seal the old unattended camera slot at a real observation break."""
        item = self.check(ticket,released=True)
        if (len(item.predictions)!=1 or item.release!=0 or item.required or item.attribute
                or item.predictions[0].motor.count_nonzero().item()):
            raise ValueError("an actual in-flight effect needs reconciliation")
        event = Record(uid,uid,at,("self",),"observation",json.dumps(dict(
                old_ticket=ticket,reason="capture_paused",result="unknown"),sort_keys=True),
                speaker="camera-boundary/1")
        self.pending = None
        return self.contextualize(event)

    @torch.inference_mode()
    def observe(self,field,uid,at,reading,mask,elapsed,broken,horizon):
        """External observation, independent of reservation, release and effects.

        The frozen action-conditional net also supplies a neutral reference
        distribution. This internal conditioning never creates a motor event,
        an attribution, or an entry in the action-effect memory.
        """
        if (not uid.startswith("scene:") or type(broken)!=bool or not 0<horizon<=3600
                or field.shape[0]!=1 or (elapsed is not None and not 0<elapsed<=3600)):
            raise ValueError("invalid observation clock or field")
        self.validate(field)
        stamp = fingerprint(field)
        earlier = self.history.read(uid)
        if earlier:
            if earlier.speaker!="external-observation/1" or json.loads(earlier.content)["field"]!=stamp:
                raise ValueError("observation ID reused")
            return dict(duplicate=True,uid=uid)
        prior = self.background_prior
        outcome = None
        if prior is not None and not broken and elapsed is not None:
            if reading is None or mask is None:
                raise ValueError("coverage required")
            self.validate(reading)
            self.validate(mask)
            outcome = prior.compare(reading,mask,self.net.c.evidence)
        if self.current is None:
            updated = self.net.begin(field)
        elif hasattr(self.net,"passive"):
            updated = self.net.passive(self.current,field)
        else:
            s = self.current
            updated = self.net.absorb(field,s.background,s.objects,s.belief,None,s.fast)
        # This value only specifies the reference law for an undisturbed
        # field. The model may be poorly calibrated on new surfaces.
        neutral = field.new_zeros((1,self.net.c.action))
        forecast = self.net.forecast(updated,neutral,field.new_tensor([horizon]))
        for t in (*vars(updated).values(),*vars(forecast).values()):
            if t is not None:
                self.validate(t)
        data = dict(field=stamp,uid=uid,observed=at,horizon=horizon,gap=broken,elapsed=elapsed,
                    state=digest_state(updated),predicted_change=float(forecast.mean()[0,:,0].mean()),
                    score=float(outcome.score[0]) if outcome else None,
                    revision_nats=float(outcome.information[0]) if outcome else None,
                    prediction=fingerprint(forecast.mean()),prior=fingerprint(prior.mean())
                    if outcome is not None else None)
        event = Record(uid,uid,at,("self",),"observation",json.dumps(data,sort_keys=True,allow_nan=False),
                       speaker="external-observation/1")
        history = self.history.commit(event)
        self.history,self.head = history,advance_head(self.head,event)
        self.background_prior,self.current = forecast,updated
        self.observations += 1
        # A motor replay suffix cannot skip an intervening unassigned field.
        # Fall back to explicit reconstruction if an old attribution changes.
        if self.attributions:
            self.anchor = None
            self.suffix = ()
        return data

    @torch.inference_mode()
    def estimate(self,actions,horizon,*,required=(),attribute=(),interpretation=None):
        """Read the current physical state even if an unrelated effect is pending."""
        if self.current is None or self.stale:
            raise ValueError("need fresh evidence or an explicit cancellation")
        for terms in (required,attribute):
            if type(terms)!=tuple or len(terms)>16 or not all(isinstance(t,Condition) for t in terms):
                raise ValueError("invalid dependencies")
        if (actions.ndim!=2 or not 1<=len(actions)<=64 or actions.size(1)!=self.net.c.action or
                not 0<horizon<=3600 or actions.abs().max()>64):
            raise ValueError("out of range")
        self.validate(actions)
        dt = actions.new_tensor([horizon])
        def given(state):
            return tuple(self.net.forecast(state,a[None].clone(),dt) for a in actions)
        alternatives = None
        if interpretation is None:
            batch = given(self.current)
        else:
            uid,scope,reading = interpretation
            if len(scope.options)*len(actions)>64:
                raise ValueError("branch budget exceeded")
            alternatives = Alternatives(uid,scope.at,scope.options,reading.weights(scope),())
            if not alternatives.open(self.history):
                raise ValueError("resolve explicit or withdrawn evidence before assuming an alternative")
            usage = self.assumptions(self.history,alternatives)
            conditional = tuple(given(self.assume(truth)) for truth in usage)
            alternatives = replace(alternatives,conditional=conditional,usage=usage)
            batch = tuple(alternatives.mix(i) for i in range(len(actions)))
        checks = []
        estimates = []
        for p in batch:
            for t in vars(p).values():
                self.validate(t)
                checks.append(fingerprint(t))
            estimates.append(float(p.mean()[0,:,0].mean()))
        return batch,alternatives,checks,estimates

    @torch.inference_mode()
    def prospect(self,cursor,**conditions):
        """Ordinary structured actions use learned dynamics on this physical prefix."""
        if self.current is None or self.stale or not cursor.enc.past:
            raise ValueError("unsettled physical state")
        frame = self.history.read(cursor.enc.past[-1].uid)
        if not frame or json.loads(frame.content)["state"]!=digest_state(self.current):
            raise ValueError("observation and persistent state disagree")
        return cursor.predict(**conditions)

    @torch.inference_mode()
    def forecast(self,actions,horizon,*,required=(),attribute=(),interpretation=None):
        if self.pending is not None:
            raise ValueError("need fresh evidence or an explicit cancellation")
        batch,alternatives,checks,estimates = self.estimate(
            actions,horizon,required=required,attribute=attribute,interpretation=interpretation)
        self.serial += 1
        identity = (self.revision,self.head,self.serial,digest_state(self.current),checks,
                    horizon,required,attribute)
        if alternatives:
            identity += (alternatives.reading,)
        ticket = sha256(repr(identity).encode()).hexdigest()
        self.pending = Proposal(ticket,batch,horizon,required,attribute,alternatives=alternatives)
        return dict(ticket=ticket,version=self.version,predicted_activity=estimates,
                    forecasts=sha256("".join(checks).encode()).hexdigest())

    def assumptions(self,history,alternatives):
        uid = "physical:assume:"+self.head
        at = alternatives.at
        def usage(atom):
            view = history.imagine(Record(uid,uid,at,("self",),"assumption",
                                          reasons=(Support(atom,at),)))
            return tuple(credible(view,terms) for terms,_ in self.attributions)
        return tuple(usage(atom) for atom in alternatives.options)

    def assume(self,truth):
        """Reassign past credit in a private branch. No receipt or live state is mutated."""
        if truth==tuple(used for _,used in self.attributions):
            return self.current
        state = self.reconstruct(truth)
        if state is None:
            raise ValueError("cannot rebuild this historical alternative")
        return state

    def check(self,ticket,*,released=False):
        if (self.pending is None or self.pending.ticket!=ticket
                or (self.pending.release is not None)!=released):
            raise ValueError("unknown, stale or already released proposal")
        return self.pending

    @torch.inference_mode()
    def goal(self,ticket,target,weight,price=None):
        """An externally given goal is a query. It never enters the posterior."""
        item = self.check(ticket)
        self.validate(target)
        self.validate(weight)
        if weight.min()<0 or weight.max()>1 or not weight.any():
            raise ValueError("a goal must be observable")
        options = item.predictions
        costs = [0.]*len(options) if price is None else price
        if len(costs)!=len(options) or not all(math.isfinite(v) and v>=0 for v in costs):
            raise ValueError("one finite cost per action")
        scores = [float(p.compare(target,weight,self.net.c.evidence).score[0]) for p in options]
        merits = [s-c for s,c in zip(scores,costs)]
        return dict(ticket=ticket,scores=scores,selected=max(range(len(options)),key=merits.__getitem__))

    @torch.inference_mode()
    def investigate(self,ticket,target,weight,cost,coverage=1.):
        """One-step value of a fallible observation under an explicit utility surrogate.

        Conditional on each explanation, predict which action best matches
        the supplied goal. Award one unit for selecting that action, sharing
        ties. A failed inspection costs the same and reveals nothing. This
        surrogate must be graded separately against actual outcomes.
        """
        item = self.check(ticket)
        branches = item.alternatives
        if (branches is None or type(cost) not in (int,float) or not math.isfinite(cost)
                or cost<0 or type(coverage) not in (int,float) or not 0<=coverage<=1):
            raise ValueError("a tentative forecast, price and expected coverage are required")
        mixture = self.goal(ticket,target,weight)
        rows = [[float(p.compare(target,weight,self.net.c.evidence).score[0]) for p in row]
                for row in branches.conditional]
        return decision.inspect(ticket,rows,branches.weights,cost,coverage,branches.reading,mixture["scores"])

    def release(self,ticket,index):
        item = self.check(ticket)
        if self.stale or not credible(self.history,item.required):
            raise ValueError("uncertain evidence for this plan")
        if type(index)!=int or not 0<=index<len(item.predictions):
            raise ValueError("invalid action index")
        if index!=getattr(item.query,"selected",index):
            raise ValueError("different action from the reviewed selection")
        if getattr(item.query,"needs_binding",False):
            raise ValueError("bind the actual observations before releasing this action")
        self.pending = replace(item,release=index)
        return dict(ticket=ticket,index=index,motor=item.predictions[index].motor[0].tolist())

    def cancel(self,ticket):
        self.check(ticket)
        self.pending = None
        return self.status()

    def denied(self,ticket):
        """Only on a definitive negative receipt. Never silently retry an uncertain effect."""
        self.check(ticket,released=True)
        self.pending = None
        return self.status()

    def integrate(self,state,prediction,step,trust):
        if trust:
            return self.net.learn(state,prediction,step.reading,step.mask,step.field,
                                  step.field.new_tensor([step.elapsed]))[0]
        # Keep the perceived field and the fact the action happened. Its *attribution*
        # has lost support, so neither the effect encoder nor the fast matrix may use it.
        if hasattr(self.net,"passive"):
            return self.net.passive(state,step.field)
        return self.net.absorb(step.field,state.background,state.objects,state.belief,None,state.fast)

    def reconstruct(self,truth):
        if self.anchor is None or len(truth)!=len(self.suffix):
            return None
        state = self.anchor
        for step,use in zip(self.suffix,truth):
            pred = self.net.forecast(state,step.motor,step.motor.new_tensor([step.horizon]))
            state = self.integrate(state,pred,step,use)
        for value in vars(state).values():
            if value is not None:
                self.validate(value)
        return state

    @torch.inference_mode()
    def commit(self,event):
        """Atomically revise evidence, dependent hidden state, and unissued plans."""
        if (self.current is None or event.uid.startswith("physical:") or
                event.origin.startswith("physical:") or any(
                    c.origin.startswith("physical:") for c in event.cuts)):
            raise ValueError("reserved receipt namespace")
        history = self.history.commit(event)
        if history is self.history:
            return self.status()
        truth = tuple(credible(history,terms) for terms,_ in self.attributions)
        affected = truth!=tuple(used for _,used in self.attributions)
        updated = self.reconstruct(truth) if affected else self.current
        pending = self.pending
        if pending is not None and pending.release is None:
            changed = any(t.check(history)!=t.check(self.history)
                          for t in pending.required+pending.attribute)
            alt = pending.alternatives
            if (changed or affected or (pending.query and pending.query.changed(self.history,history))
                    or (alt and (not alt.open(history)
                    or self.assumptions(history,alt)!=alt.usage))):
                pending = None
        new_head = advance_head(self.head,event)
        self.history,self.pending,self.head = history,pending,new_head
        if affected:
            self.attributions = tuple((row[0],flag) for row,flag in zip(self.attributions,truth))
            if updated is None:
                self.stale = True
                self.current = self.net.begin(self.current.field)
            else:
                self.current = updated
                self.rebuilt += 1
        return self.status()

    @torch.inference_mode()
    def receive(self,ticket,applied,field,reading,mask,elapsed,*,paired=False):
        item = self.check(ticket,released=True)
        if getattr(item.query,"paired",False)!=paired:
            raise ValueError("a reviewed trial needs its paired observation")
        chosen = item.predictions[item.release]
        if (applied.shape!=chosen.motor.shape or not torch.equal(applied,chosen.motor)
                or not 0<elapsed<=3600 or field.shape[0]!=1):
            raise ValueError("unexpected physical receipt")
        for x in (field,reading,mask):
            self.validate(x)
        if mask.min()<0 or mask.max()>1:
            raise ValueError("invalid coverage")
        step = Transition(ticket,item.attribute,applied.clone(),item.horizon,elapsed,
                          field.clone(),reading.clone(),mask.clone())
        trust = credible(self.history,item.attribute) and not self.stale
        outcome = chosen.compare(reading,mask,self.net.c.evidence)
        # Credit uses the currently valid context. Score the archived prior even
        # when a revision arrived while the real action was in flight.
        active = self.net.forecast(self.current,applied,applied.new_tensor([item.horizon]))
        next_state = self.integrate(self.current,active,step,trust)
        for t in (*vars(next_state).values(),*vars(outcome).values()):
            if t is not None:
                self.validate(t)
        uid = "physical:"+ticket
        physical = Record(uid,uid,self.version,("self",),"receipt",json.dumps(dict(
                action=applied[0].tolist(),field=fingerprint(field),reading=fingerprint(reading),
                coverage=fingerprint(mask),elapsed=elapsed,horizon=item.horizon,
                forecast=fingerprint(chosen.mean())),sort_keys=True,allow_nan=False))
        history = self.history.commit(physical)
        new_head = advance_head(self.head,physical)
        if item.attribute or self.attributions:
            if len(self.attributions)<self.replay_limit:
                if not self.attributions:
                    self.anchor = self.current
                self.suffix += (step,)
            else:
                self.anchor = None
                self.suffix = ()
            self.attributions += ((item.attribute,trust),)
        self.current,self.history,self.head = next_state,history,new_head
        self.pending = None
        self.received += 1
        return dict(**self.status(),score=float(outcome.score[0]),attributed=trust,
                    revision_nats=float(outcome.information[0]) if trust else None)
