"""Learn from the next received observation of an existing reference.

N01 supplies the recurrent scene representation. The frozen backbone supplies
a bounded residual from its *already available* numerical write, if any.
The exchange Link's reader and writer share parameters across all references.
No registration-specific weight, UI name, coordinate, clock or OCR input.

Measure the online forecast before the next update. Retain simple empirical
alternatives as explicit competitors. Units are empirical probabilities,
not a statement that the region or situation has been understood.
"""
from collections import Counter,deque
from hashlib import sha256
import json
import math

import torch
from torch.nn import functional as F

from . import exchange
from .basis import Record
from .conjecture import canonical,digest
from .world_loop import digest_state


VERSION = "observation-learning/1"
COLUMNS = exchange.WIDTH
WINDOW = 4
EXPERTS = ("empirical","last","neural")
SIMULATIONS = ("no_scene","no_writer","no_history","no_inputs")
MODES = (*EXPERTS,*SIMULATIONS,"mix")
SEED = 143


def summary(tensor):
    """Fold an arbitrary width signal to a fixed width without reading text."""
    t = tensor.detach().float().cpu().reshape(-1)
    if t.numel()==0 or not torch.isfinite(t).all():
        raise ValueError("missing or nonfinite block")
    t = F.pad(t,(0,(-len(t))%COLUMNS)).reshape(-1,COLUMNS)
    block = t.sum(0)
    return F.normalize(block,dim=0)*COLUMNS**.5


def vision(code):
    return summary(code.float().mean(0)).tolist()


def scene(state):
    if state is None:
        return torch.zeros(COLUMNS)
    blocks = [summary(t) for t in (state.background,state.objects,state.belief,state.fast)
              if t is not None and t.numel()]
    return torch.stack(blocks).mean(dim=0)


def vector(state,readout):
    output = torch.tensor(readout,dtype=torch.float32) if readout is not None else torch.zeros(COLUMNS)
    if (output.shape!=(COLUMNS,) or not torch.isfinite(output).all()
            or output.abs().max()>COLUMNS**.5+.00001):
        raise ValueError("malformed written representation")
    return torch.stack((scene(state),output))


def seal(net):
    h = sha256(VERSION.encode())
    for name,parameter in net.named_parameters():
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def nll(p,hit):
    return -math.log(max(1.e-8,p if hit else 1-p))


class Reference:
    def __init__(self):
        self.hits = self.count = 0
        self.last = None
        self.codes = deque(maxlen=3)
        self.recent = deque(maxlen=WINDOW)
        self.pending = None
        self.losses = Counter()

    def exemplars(self):
        return tuple(self.recent)

    def combine(self,neural):
        """Log-score averaging. An inferior expert gradually loses influence."""
        empirical = (self.hits+.5)/(self.count+1)
        last = (.5 if self.last is None else .9 if self.last else .1)
        forecasts = dict(empirical=empirical,last=last,**neural)
        least = min(self.losses[k] for k in EXPERTS)
        masses = {k:math.exp(least-self.losses[k]) for k in EXPERTS}
        total = sum(masses.values())
        forecasts["mix"] = sum(masses[k]*forecasts[k] for k in EXPERTS)/total
        return forecasts,masses["neural"]/total


def masked(blocks,mode):
    if mode=="no_scene":
        return torch.stack((torch.zeros_like(blocks[0]),blocks[1]))
    if mode=="no_writer":
        return torch.stack((blocks[0],torch.zeros_like(blocks[1])))
    if mode=="no_inputs":
        return torch.zeros_like(blocks)
    return blocks


class Exchange:
    """One online adapter, bounded state per active reference, no side checkpoint."""
    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.net = exchange.Link().cpu()
        # The separate soft-prompt head needs language supervision. It
        # cannot be trained with a binary outcome and is not used here.
        self.net.to_language.requires_grad_(False)
        self.params = tuple(p for p in self.net.parameters() if p.requires_grad)
        self.optimizer = torch.optim.Adam(self.params,lr=.004,foreach=False)
        self.weights = seal(self.net)
        self.initial = self.weights
        self.tracks = {}
        self.released = self.closed = self.censored = self.imprints = self.attested = 0
        self.score = Counter()
        self.log_loss = Counter()
        self.classes = Counter()
        self.revised = 0
        self.origins = Counter()
        self.outline = "0"*64

    def logits(self,prior,features,modes):
        n = len(modes)
        context = torch.zeros(n,*features.shape)
        for x,actual in prior:
            group = torch.stack([masked(x,k) for k in modes])
            context = self.net.remember(context,group,torch.full((n,),actual,dtype=torch.bool))
        if "no_history" in modes:
            context[modes.index("no_history")] = 0.
        data = torch.stack([masked(features,k) for k in modes])
        output,_ = self.net.anticipate(context,data)
        return output

    @torch.no_grad()
    def predict(self,r,features):
        modes = ("neural",*SIMULATIONS)
        p = self.logits(r.exemplars(),features,modes).sigmoid().tolist()
        if not all(0<=x<=1 for x in p):
            raise ValueError("nonfinite forecast")
        return r.combine(dict(zip(modes,p)))

    def learn(self,r,features,actual):
        self.optimizer.zero_grad(set_to_none=True)
        logit = self.logits(r.exemplars(),features,("neural",))
        loss = F.binary_cross_entropy_with_logits(logit,torch.tensor([float(actual)]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        self.optimizer.step()
        new = seal(self.net)
        self.revised += int(new!=self.weights)
        self.weights = new
        r.recent.append((features,actual))
        r.count += 1
        r.hits += int(actual)
        r.last = actual

    def settle(self,track,point,acquired,recorded):
        r = self.tracks[track]
        if not r.pending:
            return None
        prior = r.pending
        r.pending = None
        old = prior["report"]
        receipt = dict(track=track,forecast=old["id"],source=old["source"],actual=None)
        if (point is None or old["rect"]!=point["rect"] or
                (not recorded and acquired<=prior.get("issued",2**53)) or old["recorded"]!=recorded):
            self.censored += 1
            return receipt
        if point["seq"]<=old["seq"]:
            raise ValueError("prediction requires a new observation")
        # Candidate set was sealed with the prediction. Never use a key
        # written by the newly received frame to decide earlier evidence.
        actual = point["key"] not in old["keys"]
        receipt["actual"] = actual
        self.closed += 1
        self.attested += int(not recorded)
        self.classes["new" if actual else "repeat"] += 1
        self.origins["with_write" if old["imprint"] else "without_write"] += 1
        for k,p in old["probabilities"].items():
            self.score[k] += (p-float(actual))**2
            self.log_loss[k] += nll(p,actual)
            r.losses[k] += nll(p,actual)
        receipt["surprise"] = nll(old["probabilities"]["mix"],actual)
        self.learn(r,prior["features"],actual)
        return receipt

    def release(self,owner,p,entry,readout):
        track = p["track"]
        r = self.tracks.setdefault(track,Reference())
        if r.pending:
            raise ValueError("unsettled observation")
        r.codes.append(p["key"])
        features = vector(owner.current,readout["vector"] if readout else None)
        forecast,weight = self.predict(r,features)
        if readout:
            self.imprints += 1
        record = dict(id=entry["id"],source=entry["source"],seq=p["seq"],rect=p["rect"],
                      track=track,keys=list(r.codes),steps=r.count,probabilities=forecast,
                      neural_weight=weight,parameters=self.weights,
                      imprint=readout["uid"] if readout else None,block=digest(features.tolist()),
                      decided=entry["decided"],recorded=entry["recorded"])
        r.pending = dict(report=record,features=features)
        self.released += 1
        return record

    def mark(self,entry,issued):
        if issued<entry["decided"]:
            raise ValueError("non-monotonic observation boundary")
        for point in entry["points"]:
            region = self.tracks.get(point["track"])
            if region and region.pending:
                region.pending["issued"] = issued

    def lookup(self,point):
        group = self.tracks.get(point["track"])
        if not group or not group.pending:
            return None
        row = group.pending["report"]
        return row if row["seq"]==point["seq"] and row["keys"][-1]==point["key"] else None

    def advance(self,owner,entry):
        source = entry["source"]
        observation = owner.history.read(source)
        if (entry.get("policy")!=VERSION or not observation or
                entry["id"]!="anticipation:"+source or owner.history.read(entry["id"])):
            raise ValueError("invalid learning boundary")
        points = entry["points"]
        changed = {x["track"]:x for x in points}
        removing = entry["retire"]
        if (len(changed)!=len(points) or len(points)>3 or len(set(removing))!=len(removing)
                or any(track not in self.tracks for track in removing)):
            raise ValueError("unbound or repeated reference")
        parents = [source]
        receipts = []
        for track in sorted(set(removing)|set(changed)):
            if track not in self.tracks:
                continue
            close = self.settle(track,changed.get(track),entry["acquired"],entry["recorded"])
            if close:
                receipts.append(close)
                parents.append(close["source"])
            if track in removing:
                del self.tracks[track]
        predictions = []
        if not entry["terminal"]:
            for p in points:
                binding = entry["imprints"].get(p["track"])
                if binding:
                    im = owner.history.available(binding["uid"],entry["decided"])
                    if im is None:
                        raise ValueError("obsolete visual memory")
                    data = json.loads(im.content)
                    if (data.get("kind")!="impression" or data["point"]["track"]!=p["track"] or
                            data["point"]["seq"]>p["seq"] or binding["seal"]!=data["desc"]["seal"]):
                        raise ValueError("wrong or future visual memory")
                    parents.append(binding["uid"])
                predictions.append(self.release(owner,p,entry,binding))
        body = dict(kind="outlook",returns=receipts,forecasts=predictions,
                    state=digest_state(owner.current) if owner.current is not None else None,
                    version=VERSION,observation=source,parameters=self.weights)
        self.outline = digest([self.outline,body])
        data = canonical(body)
        # Wide simultaneous changes can exceed a single short history
        # record. The original operation preserves all inputs for replay.
        if len(data.encode())>8192:
            data = canonical(dict(kind="outlook",seal=digest(body),observation=source,version=VERSION))
        event = Record(entry["id"],entry["id"],entry["decided"],("self",),"derived",data,
                       based_on=tuple(dict.fromkeys(parents)),speaker=VERSION)
        owner.contextualize(event)
        return body

    def report(self):
        n = max(1,self.closed)
        return dict(version=VERSION,updates=self.closed,censored=self.censored,
                    pending=sum(int(t.pending is not None) for t in self.tracks.values()),
                    issued=self.released,states=len(self.tracks),using_imprint=self.imprints,
                    timed_live=self.attested,changed_weights=self.revised,origins=dict(self.origins),
                    initial=self.initial,current=self.weights,trace=self.outline,
                    trained_parameters=sum(p.numel() for p in self.params),
                    classes=dict(self.classes),brier={k:self.score[k]/n for k in MODES},
                    nats={k:self.log_loss[k]/n for k in MODES})
