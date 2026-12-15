"""Causal extension of N01's observation kernel, used by the owner and by fit.

The camera continues to own the physical state. Measurements, accepted
semantic writes, issued attempts and actual tool returns are different
transitions. A read is a value, not an action or a state reservation.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import activities as a,daily_adapter
from .conjecture import canonical,digest
from .source_link import Referenced
from .state_link import normalize


FORMAT = "experience-state/1"
SCENE = "external-observation/1"
ROLES = (SCENE,a.INNER,a.ACTOR,a.REPORT)
WINDOW = 8
ACTION = 48


def number(x):
    return type(x) in (float,int) and abs(x)<1.e16


def magnitude(x):
    return math.asinh(x) if number(x) else 0.


def action(tool=None,args=None,*,horizon=10.,references=(),permitted=None,available=True):
    """An open, permutation-stable encoding, shared across tools.

    Source IDs are identities, not numerical features. Bind them outside
    the network and expose their kinds, the number of grounds and explicit
    availability instead of embedding an ever increasing ID.
    """
    out = [0.]*ACTION
    out[:6] = [float(bool(tool)),math.log1p(horizon),min(len(references),64)/10,
               float(permitted is True),float(permitted is False),float(available)]
    if not tool:
        return out
    def add(path,v=1.):
        h = sha256(path.encode()).digest()
        out[6+h[0]%(ACTION-6)] += (-1 if h[1]&1 else 1)*v
    def collect(obj,k,level):
        if level>4:
            return
        if type(obj)==dict:
            for key in sorted(obj):
                collect(obj[key],k+"/"+key,level+1)
        elif type(obj)==list:
            for j,v in enumerate(obj[:16]):
                collect(v,k+"/"+str(j),level+1)
        elif number(obj):
            add(k,magnitude(obj)/5.)
            add("linear"+k,math.tanh(obj/1024.))
        elif type(obj) in (bool,str):
            v = str(obj)
            add(k+"="+v if len(v)<=40 and ":" not in v else k)
    add("tool/"+tool)
    collect(args or {},tool,0)
    for role in set(x.partition(":")[0] for x in references):
        add("basis/"+role)
    return out


@dataclass(frozen=True)
class Sight:
    uid: str
    screen: str
    time: float
    elapsed: float|None
    covered: bool
    broken: bool
    recorded: bool

    @classmethod
    def bind(cls,scene,value):
        summary = value["summary"]
        at = summary.get("acquired") or scene["observed"]/1.e6
        ok = bool(value.get("screen") and summary.get("visual_covered",summary.get("covered"))
                  and not summary.get("view_missing"))
        return cls(scene["uid"],value.get("screen"),at,scene.get("elapsed"),ok,
                   scene.get("gap",True),bool(value.get("recorded")))

    def compare(self,earlier):
        if not (self.covered and earlier.covered and not self.broken and
                not self.recorded and not earlier.recorded and self.elapsed is not None and
                self.time>earlier.time):
            return None
        return float(self.screen!=earlier.screen)

    def match(self,earlier,horizon=10.):
        return (self.compare(earlier) is not None and
                abs(self.time-earlier.time-horizon)<=.2*horizon and
                abs(self.elapsed-horizon)<=.2*horizon)


def changes(scene,field,previous):
    """Keep the original innovation and field/slot geometry used by the pilot."""
    valid = previous is not None and not scene["gap"] and scene["elapsed"] is not None
    delta = (field-previous).abs() if valid else torch.zeros_like(field)
    change = torch.cat((delta.mean(0),delta.amax(0))).mul(1000).log1p()
    stats = [float(valid),math.log1p(scene.get("elapsed") or 0.),scene["predicted_change"],
             magnitude(scene.get("score")),magnitude(scene.get("revision_nats"))]
    return torch.cat((change,torch.tensor(stats)))


def evidence(frame,summary,body,past):
    """Current and prior receptions only. No time-to-next-sample feature."""
    values = {m["metric"]:m.get("value") for m in body if m.get("coverage")==1. and not m.get("error")}
    fine = (summary.get("fine") or {}).get("counts",{})
    v = [float(frame.covered),float(frame.broken),float(frame.recorded),
         magnitude(frame.elapsed),float(summary.get("audio_covered") is True),
         magnitude(summary.get("active")),magnitude(summary.get("audio_peak")),
         magnitude(summary.get("audio_seconds")),magnitude(summary.get("gap"))]
    for key in ("packets","changed","novel","returned","regions","expected","gap"):
        v += [magnitude(fine.get(key))]
    for metric in ("headroom","free","uptime","cpu","child-cpu"):
        x = values.get(metric)
        v += [float(number(x)),magnitude(x)/16.]
    # Time has both absolute phase and elapsed intervals. These are general
    # time coordinates, not any assumption about what caused a visible change.
    for period in (1.,2.,5.,10.,20.,30.,60.,300.):
        phase = math.tau*(frame.time%period)/period
        v.extend((math.sin(phase),math.cos(phase)))
    recent = list(reversed(past[-WINDOW:]))
    valid = frame.covered and not frame.broken
    for i in range(WINDOW):
        if i>=len(recent):
            valid = False
        if valid:
            p = recent[i]
            valid = p.covered and p.time<frame.time and not p.recorded
        if valid:
            v += [1.,float(frame.screen!=p.screen),math.log1p(frame.time-p.time)]
            valid = not p.broken
        else:
            v += [0.,0.,0.]
    return v


EVIDENCE = 42+3*WINDOW
TAGS = len(ROLES)+13


def occurrence(source,body,at,last,pending=False):
    # Admission of an interpretation is not confirmation of its contents.
    v = [float(source==k) for k in ROLES]
    v += [magnitude(max(0.,at-last)) if last else 0.,float(pending)]
    r = body.get("request",{}) if source in (a.INNER,a.ACTOR) else {}
    v += [float(bool(r.get(k))) for k in ("finding","idea","goal","question","commitment","corrects")]
    v += [float(body.get("status")==k) for k in ("confirmed","failed","unknown")]
    if source==a.REPORT and body.get("actual_start") and body.get("actual_end"):
        v += [1.,magnitude((body["actual_end"]-body["actual_start"])/1.e6)]
    else:
        v += [0.,0.]
    return v


class Batch(NamedTuple):
    field: torch.Tensor
    slots: torch.Tensor
    belief: torch.Tensor
    change: torch.Tensor
    evidence: torch.Tensor
    source: torch.Tensor
    intervention: torch.Tensor
    content: torch.Tensor
    known: torch.Tensor

    def take(self,idx):
        return Batch(*(t[idx] for t in self))

    def to(self,device):
        return Batch(*(t.to(device) for t in self))


class Posterior(NamedTuple):
    observed: torch.Tensor
    latent: torch.Tensor
    memory: torch.Tensor
    reference: torch.Tensor

    def bank(self):
        return torch.cat((self.observed,self.latent[:,None],self.memory),1)

    def take(self,idx):
        return Posterior(*(t[idx] for t in self))

    def last(self):
        return self.take(slice(-1,None))


class Resident(Referenced):
    """The original field, object, speech, GRU and three-expert read layers."""
    def __init__(self,c):
        super().__init__(c)
        d = c.width
        self.measure = nn.Sequential(nn.Linear(EVIDENCE,d),nn.SiLU(),nn.Linear(d,d))
        self.record = nn.Sequential(nn.Linear(TAGS+ACTION,d),nn.SiLU(),nn.Linear(d,d))
        self.physical_write = nn.Linear(d,d)
        self.motor = nn.Sequential(nn.Linear(ACTION,d),nn.SiLU(),nn.Linear(d,2*d))
        self.joint = nn.Sequential(nn.Linear(3*d,2*d),nn.SiLU(),nn.Linear(2*d,2*d))
        self.register_buffer("average",torch.zeros(EVIDENCE))
        self.register_buffer("inverse",torch.ones(EVIDENCE))
        self.register_buffer("probe",torch.zeros(1,c.hidden,dtype=torch.bfloat16))
        self.register_buffer("symbols",torch.zeros(2,dtype=torch.long))
        self.bound = .125

    @torch.no_grad()
    def initialise(self,prior,data,cue,ids):
        if prior.c!=self.c or cue.shape!=self.probe.shape:
            raise ValueError("different state geometry")
        result = self.load_state_dict(prior.state_dict(),strict=False)
        if result.unexpected_keys:
            raise ValueError("different prior interface")
        self.probe.copy_(cue)
        self.symbols.copy_(torch.tensor(ids))
        x = data.evidence[data.source[:,0].bool()]
        self.average.copy_(x.mean(0))
        self.inverse.copy_(x.var(0,unbiased=False).clamp_min(.025).rsqrt())
        # The old last layer targeted a different field event and saturated
        # on an all-success prefix. Keep the shared layers and refit its output.
        self.effects[-1].reset_parameters()
        # The pilot adapted to cloze positions, not unrestricted text. Keep
        # its reader and three experts, reduce the initial uncalibrated gain.
        self.adapt.mul_(.1)

    def advance(self,x,start=None,*,write_mask=None):
        base = self.observe(x.field,x.slots,x.belief,x.change)
        vital = self.measure(((x.evidence-self.average)*self.inverse).clamp(-6,6))
        typed = self.record(torch.cat((x.source,x.intervention),-1))
        sensed = base+vital[:,None]
        # Update the current physical context with the accepted content. The
        # read at the start of a turn is never copied over the current state.
        proposed = self.propose(sensed,x.content)
        allowed = x.known.bool()
        if write_mask is not None:
            allowed = allowed & write_mask.bool()
        selected = allowed.nonzero().flatten()
        zeros = proposed.new_zeros
        if start is None:
            initial = zeros((1,1,self.c.width))
            slot = zeros((1,self.c.episode_size,self.c.width))
            last = zeros((1,self.c.hidden))
        else:
            initial = start.latent[-1:][None]
            slot = start.memory[-1:]
            last = start.reference[-1:]
        index = allowed.long().cumsum(0)
        memories = torch.cat((slot,proposed[selected]),0)[index]
        reference = torch.cat((last,x.content[selected,-1].float()),0)[index]
        drive = self.physical_write(normalize(sensed.mean(1)))+typed+vital
        drive = drive+normalize(proposed.mean(1))*allowed[:,None]
        updated = self.update(drive[None],initial)[0][0]
        return Posterior(sensed,updated,memories,reference)

    def predict(self,state,action):
        """No lease, ticket, mutation, or assumption of external success."""
        world = state.observed.mean(1)
        feedback = torch.cat((state.latent,world,state.memory.mean(1)),-1)
        joint = self.joint(normalize(feedback))+torch.cat((state.latent,world),-1)
        params = self.effects(joint+self.motor(action))
        return params

    def coefficients(self,state):
        """Materialise two content-dependent keys, including the last write.

        The exact token query and addition are used by both the worker and
        the differentiated suffix. There is no detached language loss head.
        """
        cue = self.probe.float().expand(len(state.latent),-1)
        previous = state.reference
        recent = torch.where(previous.norm(dim=-1,keepdim=True)>0,previous,cue)
        keys = torch.stack((cue,normalize(recent)*cue.std()),1)
        scaled = super().read(keys,state.bank())
        signal = (scaled-keys)/keys.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-6)
        values = self.bound*torch.tanh(signal/self.bound)
        return keys.bfloat16(),values.bfloat16()

    def answer(self,tail,state):
        keys,values = self.coefficients(state)
        cue = self.probe[:,None].expand(len(keys),-1,-1)
        conditioned = daily_adapter.attend(cue,keys,values)
        out = tail.hidden(cue,conditioned)
        return tail.logits(out[:,0],self.symbols),conditioned
