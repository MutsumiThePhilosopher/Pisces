"""Semantic observations and pre-commit readouts inside the ordinary journal.

Only an existing cognition request can use the model slot. The observation
is prefilled without an autobiographical prompt, current intention or future
label. An imagined consequence cannot add an entry to the observation bank.
"""
from dataclasses import dataclass
import json

import torch
from safetensors.torch import load_file,load,save

from . import (activities as a,av_state,av_dynamics,daily_adapter,experience_meaning as em,
               experience_outlook as model,experience_state as es,experience_follow as follow)
from . import semantic_credit as credit
from .conjecture import digest
from .trajectory import materialize,attachment


OBSERVED = "semantic-observation/1"
FORECAST = "semantic-prediction/1"


def order_action(offer,log):
    row = log.read(offer["intent"])
    value = json.loads(materialize(log.db,row["proposal"]))
    tool = value["request"]["tool"]
    if digest([tool,value["args"]])!=offer["parameters"]:
        raise ValueError("mismatched semantic request")
    return es.action(tool,value["args"],references=row["refs"],permitted=True,available=True)


def check_rows(db,origins,limit):
    wanted = set(origins)
    sql = """SELECT json_extract(body,'$.exhibit.id'),json_extract(body,'$.payload')
             FROM audit WHERE kind='neural' AND seq<=? AND json_extract(body,'$.exhibit.source') IN (?,?)"""
    for uid,payload in db.execute(sql,(limit,a.REPORT,av_state.DERIVED)):
        if uid in wanted:
            if origins[uid]!=payload:
                raise ValueError("semantic memory is not bound to this history")
            wanted.remove(uid)
    if wanted:
        raise ValueError("missing semantic sources")


@dataclass(frozen=True)
class Offer:
    at: int
    state: object
    scene: object
    query: torch.Tensor
    tool: str|None
    version: str
    generation: int
    todo: tuple


class Reader:
    """A rebuildable view on the same stream as the posterior."""
    def __init__(self,directory,release,db):
        from .resident_cursor import checked,asset
        entry = release.entry["semantics"]
        paired = entry.get("format")==follow.FORMAT
        if paired:
            from .experience_follow_fit import restore,unpack
        else:
            from .experience_outlook_fit import restore
        if entry["grade"] not in ("trial","promoted"):
            raise ValueError("unknown semantic grade")
        self.seal = entry["seal"]
        self.grade = entry["grade"]
        path = asset(directory,entry["name"])
        checked(path,self.seal)
        raw = load_file(str(path))
        meta = json.loads(raw["metadata"].numpy().tobytes())
        self.head,fit = restore(asset(directory,meta["fit"]),meta["weights"])
        base = fit["ancestry"]
        self.width = self.head.width
        n = len(meta["support"])
        if (any(meta.get(k)!=v for k,v in fit.items()) or base["version"]!=release.version
                or base["world"]!=release.meta["world"] or self.width!=release.model.c.width
                or base["backbone"]!=release.meta["language"] or base["target"]!=em.TARGET
                or not n or len(set(meta["support"]))!=n or set(meta["payloads"])!=set(meta["support"])
                or raw["inputs"].shape!=(n,sum(self.head.groups)) or raw["observed"].shape!=(n,2560)
                or raw["arrived"].shape!=(n,) or not all(t.isfinite().all() for t in raw.values())
                or (raw["arrived"][1:]<raw["arrived"][:-1]).any()
                or meta["last"]>release.binding["through"]):
            raise ValueError("wrong semantic release ancestry")
        check_rows(db,meta["payloads"],meta["last"])
        self.memory = model.Memory(raw["inputs"],raw["arrived"],raw["observed"],meta["support"])
        self.tools = frozenset(meta["operations"])
        self.weights = meta["weights"]
        self.initial = self.memory
        self.original = unpack(meta,raw,self.initial,self.width) if paired else None
        self.reset()

    def reset(self):
        self.memory = self.initial
        self.transitions = self.original
        self.actors = {}
        self.elapsed = {}
        self.registrations = {}
        self.keys = {}
        self.last = self.scene = None
        self.pending = {}
        self.measured = {}
        self.next_scene = None
        self.closed = None
        self.reuse = {}
        self.latest = None
        self.instrument = {}
        self.switched = set()
        self.measurement = None

    def revise(self):
        """Keep measured values, censor open forecasts after a premise change."""
        self.next_scene = self.closed = self.last = None
        self.pending.clear()
        self.registrations.clear()
        self.keys.clear()
        self.elapsed.clear()
        self.reuse.clear()

    def restore_tail(self,db,after):
        # Replay receipts and measurements only. No decoder or device call.
        sources = (av_state.DERIVED,OBSERVED,FORECAST,a.ACTOR,a.REPORT,a.LANGUAGE)
        sql = """SELECT seq,body FROM audit WHERE kind='neural' AND seq>?
                 AND json_extract(body,'$.operation')='intake'
                 AND (json_extract(body,'$.exhibit.source') IN (?,?,?,?,?)
                    OR (json_extract(body,'$.exhibit.source')=?
                        AND json_extract(body,'$.exhibit.operation')='meaning')) ORDER BY seq"""
        for seq,body in db.execute(sql,(after,*sources)):
            event = json.loads(body)
            _,r = json.loads(materialize(db,event["payload"]))
            self.consume(db,seq,event,r)

    def basis(self,turn,device,view):
        """A measurement belongs to the actual prefill, not the next plan."""
        if self.measurement is None:
            raise ValueError("missing semantic instrument")
        ref,job,result,service = self.measurement
        if (job!=turn or result.get("output_device")!=device
                or result.get("pixels")!=[view] or result.get("context")!=digest(em.QUERY)):
            raise ValueError("different semantic prefill")
        # Local warm jobs omit service metadata. Remote responses include
        # the model of GPU and numerical runtime, even across a reattach.
        identity = (device,)
        if device.startswith("cuda"):
            identity += tuple(service[k] for k in ("accelerator","dtype","torch","transformers"))
        return ref,identity

    def consume(self,db,seq,event,r):
        source,uid = r["speaker"],r["uid"]
        if source==a.LANGUAGE and event["exhibit"].get("operation")=="meaning":
            result = json.loads(r["content"])
            self.measurement = (uid,result["turn"],result["result"],result.get("service") or {})
            return
        if source not in (av_state.DERIVED,OBSERVED,FORECAST,a.ACTOR,a.REPORT):
            return
        x = json.loads(r["content"])
        if source==av_state.DERIVED:
            scene = model.observe(db,seq,uid,event["payload"],x,event["when"])
            if scene is not None:
                self.scene = scene
                if self.next_scene:
                    before,estimate = self.next_scene
                    self.next_scene = None
                    if (before.stream==scene.stream
                            and 0<scene.captured-before.captured<=av_dynamics.MAX_GAP
                            and estimate["at"]/1.e6<scene.captured
                            and estimate["issued"]/1.e6<scene.captured):
                        self.pending[uid] = estimate
                        # History keys carry only state known before the target.
                        # Replace sensory channels with the *measured* new cue.
                        prior = load(materialize(db,estimate["forecast"]))["key"]
                        kept = 3*self.width+es.ACTION
                        self.keys[uid] = torch.cat((prior[:kept],model.senses(scene,scene.arrived)))
        elif source==a.ACTOR:
            # A later intervention censors an outstanding passive prediction.
            self.next_scene = None
            tool = x["request"]["tool"]
            self.actors[uid] = (event["when"],x["turn"],digest([tool,x.get("effect_args",x["request"].get("args"))]))
        elif source==a.REPORT:
            self.confirmed(uid,x,event["when"])
        elif source==FORECAST and x["release"]==self.seal:
            if (x.get("target")!=em.TARGET or x["weights"]!=self.weights
                    or x["when"] not in r["based_on"] or self.measured.get(x["scene"])!=x["evidence"]
                    or x["evidence"] not in r["based_on"] or x["at"]>x["issued"]):
                raise ValueError("unbound semantic prediction")
            image = load(materialize(db,x["forecast"]))
            if (image["key"].shape!=(sum(self.head.groups),) or image["predicted"].shape!=(2560,)
                    or not all(v.isfinite().all() for v in image.values())):
                raise ValueError("wrong prediction geometry")
            credit.validate(image,x)
            self.last = x
            if x["tool"]:
                self.registrations[uid] = x
            if x["tool"] is None and self.scene and self.scene.uid==x["scene"]:
                self.next_scene = self.scene,x
        elif source==OBSERVED and x["release"]==self.seal:
            key = x["origin"]
            data = load(materialize(db,x["sample"]))
            if (x["target"]!=em.TARGET or key not in r["based_on"] or key in self.measured
                    or data["value"].shape!=(2560,) or data["key"].shape!=(sum(self.head.groups),)
                    or not all(v.isfinite().all() for v in data.values())):
                raise ValueError("unbound observed content")
            ref,basis = self.basis(x["turn"],x["device"],x["view"])
            if "prefill" in x and (x["prefill"]!=ref or ref not in r["based_on"]):
                raise ValueError("semantic source changed")
            self.instrument[key] = basis
            self.measurement = None
            if key in self.keys and not torch.equal(data["key"],self.keys.pop(key)):
                raise ValueError("observation state drift")
            self.memory = self.memory.appended(key,data["key"],event["when"],data["value"].float())
            self.measured[key] = uid
            bound = self.pending.pop(key,None)
            changed = bound and self.instrument[bound["scene"]]!=basis
            if changed:
                self.switched.add(key)
                self.closed = None
            if "unpaired" in x:
                if (not changed or x["unpaired"]!=digest(bound) or "prefill" not in x
                        or {"loss","comparison","scored"}.intersection(x)):
                    raise ValueError("invalid measurement change")
                self.elapsed.pop(key,None)
            elif bound:
                original = load(materialize(db,bound["forecast"]))
                if changed and "prefill" in x:
                    raise ValueError("cannot score across instruments")
                err = (original["predicted"]-data["value"].float()).square().sum()/self.head.variance
                if (x.get("scored")!=digest(bound) or float(err)!=x.get("loss")
                        or bound["tool"] and not torch.equal(original["key"],data["key"])):
                    raise ValueError("semantic comparison changed")
                comparison = credit.settle(original,bound,data["value"],self.head.variance)
                if x.get("comparison")!=comparison:
                    raise ValueError("mismatched semantic comparison")
                if changed:
                    # Preserve the exact historical bank for the old receipt,
                    # but never reuse its score or transfer its displacement.
                    self.completed(key,event["when"],original,bound)
                    self.latest = uid
                    return
                if comparison:
                    for item in comparison["probes"]:
                        # Keep a single linked validation, never accumulate
                        # credit for receiving the same content repeatedly.
                        self.reuse[item["source"]] = dict(target=key,view=uid,
                            measured=event["when"],tool=bound["tool"],
                            improvement=item["improvement"],excluded=item["excluded"])
                self.completed(key,event["when"],original,bound)
                self.closed = dict(origin=key,view=uid,forecast=bound["when"],tool=bound["tool"],
                                   distance=x["loss"],device=x["device"],release=self.seal,
                                   expected=bound.get("consequences",{}).get("time"),
                                   actual=(self.transitions.links[-1].cost if self.transitions else None))
                if comparison:
                    self.closed["comparison"] = comparison
            elif "comparison" in x:
                raise ValueError("comparison without prior prediction")
            self.latest = uid

    def confirmed(self,uid,x,arrived):
        """Join exactly one approved pre-commit read to its actual report."""
        self.next_scene = None
        y = self.registrations.pop(x.get("semantic_prediction"),None)
        actor = self.actors.pop(x.get("order"),None)
        if (not y or not actor or x.get("status")!="confirmed" or not x.get("actual_start")
                or not x.get("actual_end") or not x.get("picture")
                or not x.get("result",{}).get("current_at_capture")):
            return
        sent,turn,args = actor
        if (y["release"]!=self.seal or y["tool"]!=x["tool"] or y["when"]!=turn
                or not y["issued"]<sent<=x["actual_start"]<=x["actual_end"]
                or y.get("parameters",args)!=args):
            return
        self.pending[uid] = y
        self.elapsed[uid] = follow.elapsed(sent,arrived,x)

    def completed(self,key,at,old,bound):
        if self.transitions is None:
            return
        link = follow.Link(bound["scene"],key,bound["tool"],bound["at"],at,
                           self.elapsed.pop(key,None))
        self.transitions = self.transitions.appended(self.memory,link,old["key"])

    @torch.no_grad()
    def alternatives(self,brain,work,observed):
        """One query for the actual proposal and its no-intervention comparison.

        Only observed returns are eligible for recall. A previous operation
        can be relevant here even if no action is currently proposed.
        """
        o = work.outlook
        book = self.transitions
        x = o.query[None]
        if o.tool:
            x = torch.cat((x,model.null_intervention(o.query,self.width)[None]))
        current = observed[None].expand(len(x),-1)
        at = torch.full((len(x),),o.at,dtype=torch.long)
        hidden = None
        banned = brain.resident.banned
        if banned or self.switched:
            hidden = torch.tensor([r.after in self.switched or r.before in banned or r.after in banned
                   or bool(banned and r.operation and brain.log.read(r.after)["order"] in banned)
                   for r in book.links])
        features = self.head.features(x,current,at,book,exclude=hidden)
        view = self.head(features,current,book)
        pred = view.value[0]
        variance = self.head.variance
        stats = dict(available=int(features[1][0].sum()),
                     variation=float(view.change[0]),timed=int((view.timed[0]>0).sum()))
        if o.tool:
            stats["passive"] = float((view.value[1]-observed).square().sum()/variance)
            stats["contrast"] = float((pred-view.value[1]).square().sum()/variance)
        if view.timed[0].any():
            stats["time"] = view.time[0].tolist()
        matches,selected = [],[]
        for active in (False,True):
            choices = [i for i,link in enumerate(book.links) if bool(link.operation)==active
                       and features[1][0,i]]
            if not choices:
                continue
            # Use unnormalised scores for the within-group order even if the
            # probability of this family under the current request is tiny.
            index = choices[int(view.scores[0,choices].argmax())]
            selected.append(index)
            link = book.links[index]
            matches.append(dict(before=link.before,after=link.after,tool=link.operation,
                 available=link.available,cost=list(link.cost) if link.cost is not None else None,
                 movement=float((book.after[index]-book.before[index]).square().sum()/variance)))
        stats["matches"] = matches
        vectors,info = credit.precommit(self.head,book,features,observed,o.tool,selected)
        return pred,float(view.dispersion[0]),stats,vectors,info

    def freeze(self,cursor,work,log):
        snap = work.snapshot
        at = snap["when"]
        order = snap.get("prospect")
        prediction = (order or {}).get("forecast")
        tool = prediction["request"] if prediction else None
        if (snap["data"].get("在途操作") or order and not prediction
                or tool and tool not in self.tools and tool!="keys"):
            return None
        if (not self.scene or self.scene.arrived>at
                or not 0<=at/1.e6-self.scene.captured<=av_dynamics.MAX_GAP
                or not log.history.available(self.scene.uid,at)):
            return None
        action = order_action(order,log) if tool else es.action()
        question = model.inputs(cursor.state,action,self.scene,at)
        requests = tuple(dict.fromkeys((*self.pending,self.scene.uid)))
        todo = tuple(k for k in requests if k not in self.measured and log.history.available(k,at))
        return Offer(at,cursor.state,self.scene,question,tool,self.seal,cursor.generation,todo)

    def sample(self,brain,work,uid,frame,value):
        """Accept only a projection of the exact previously delivered field."""
        o = work.outlook
        observed = em.observed(value,frame)
        prev = self.pending.get(uid)
        if prev:
            old = load(materialize(brain.db,prev["forecast"]))
            key = old["key"] if prev["tool"] else self.keys[uid]
        else:
            if uid!=o.scene.uid:
                raise ValueError("unexpected measurement")
            key = model.null_intervention(o.query,self.width)
        ref,basis = self.basis(work.uid,value["output_device"],frame["view"])
        data = dict(origin=uid,view=frame["view"],release=o.version,device=value["output_device"],prefill=ref,
                    kind="semantic_observation",target=em.TARGET,turn=work.uid,
                    sample=attachment(brain.db,save(dict(key=key,value=observed))))
        if prev and self.instrument[prev["scene"]]!=basis:
            data["unpaired"] = digest(prev)
        elif prev:
            error = (old["predicted"]-observed.float()).square().sum()/self.head.variance
            data.update(scored=digest(prev),loss=float(error))
            comparison = credit.settle(old,prev,observed,self.head.variance)
            if comparison:
                data["comparison"] = comparison
        brain.persist("observed",OBSERVED,data,[uid,ref])

    @torch.no_grad()
    def estimate(self,brain,work,issued):
        o = work.outlook
        last = self.memory.ids.index(o.scene.uid)
        observed = self.memory.values[last]
        facts,vectors,comparators = None,{},None
        if self.transitions is not None:
            pred,spread,facts,vectors,comparators = self.alternatives(brain,work,observed)
        else:
            y,attention = self.memory.read(self.head,o.query[None],torch.tensor([issued],dtype=torch.long))
            pred = y[0]
            spread = float((attention[0]@(self.memory.values-pred).square().sum(1))/self.head.variance)
        nearest = (self.memory.values-pred).square().sum(1)
        variance = self.head.variance
        record = dict(kind="content_prediction",target=em.TARGET,release=o.version,weights=self.weights,
            grade=self.grade,instrument_bound=True,generation=o.generation,base=work.snapshot["resident"]["numeric"],
            at=o.at,issued=issued,when=work.uid,scene=o.scene.uid,tool=o.tool,
            age=o.at/1.e6-o.scene.captured,
            evidence=self.measured[o.scene.uid],support=len(self.memory.ids),
            anchor=self.memory.ids[int(nearest.argmin())],distance=float(nearest[last]/variance),
            spread=spread,
            forecast=attachment(brain.db,save(dict(key=o.query,predicted=pred,**vectors))))
        if comparators is not None:
            record["comparators"] = comparators
        if o.tool:
            if o.tool not in self.tools:
                record["unseen_action"] = True
            record["parameters"] = work.snapshot["prospect"]["parameters"]
        if facts is not None:
            record["consequences"] = facts
        uid = brain.persist("foresight",FORECAST,record,[work.uid,record["evidence"]])
        if o.tool:
            work.snapshot["prospect"]["semantic"] = uid
        work.snapshot["meaning"] = dict(record,ref=uid)
        work.snapshot["comparison"] = self.closed
        if facts:
            # The normal theory graph resolves the sources as of the
            # snapshot. The prior forecast itself remains immutable.
            work.snapshot["reuse"] = {m["after"]:self.reuse[m["after"]]
                for m in facts["matches"] if m["after"] in self.reuse
                and self.reuse[m["after"]]["measured"]<o.at}
        return record,pred

    @torch.no_grad()
    def condition(self,cursor,work,record,pred):
        """A temporary read only. No imagined feature enters recorded experience."""
        offer = work.outlook
        if not self.current(cursor,offer):
            raise ValueError("stale semantic read")
        net = cursor.release.model
        state = offer.state
        values = pred[None,None]
        if self.transitions is not None:
            # The measurement and forecast are distinct temporary slots.
            # The measured memory alone persists and can supervise later reads.
            actual = self.memory.values[self.memory.ids.index(offer.scene.uid)]
            values = torch.cat((actual[None,None],values),1)
        extra = net.propose(state.observed,values)
        if work.snapshot.get("middle"):
            # Distinct temporal read slots. The old late residual must not
            # run on either pass of the new service.
            work.conditioned = dict(values=extra[0].detach().cpu().tolist(),
               roles=["measurement","prediction"] if self.transitions is not None else ["prediction"],
               forecast=digest(record),evidence=record["evidence"],release=self.seal)
            work.snapshot["resident"].update(conditional=dict(forecast=digest(record),
                                                       sources=work.conditioned["roles"]))
            return work.conditioned
        transient = state._replace(memory=torch.cat((state.memory,extra),1))
        k,v = net.coefficients(transient)
        old = work.neural
        _,original = daily_adapter.verify(old)
        work.neural = daily_adapter.packet(k[0],v[0],cursor.release.version,
                                          digest([old["origin"],digest(record)]))
        work.snapshot["resident"].update(read=work.neural["seal"],
            conditional=dict(before=old["seal"],forecast=digest(record),
                             rms=float((original.float()-v[0].float()).square().mean().sqrt())))
        return work.neural

    @torch.no_grad()
    def before_input(self,brain,work,request,args,refs,bound,now):
        """Price the actual proposal against the frozen, measured prefix.

        The passive forecast is not retroactively called a prediction of
        the action. This read is conditional and is never a new observation.
        """
        from dataclasses import replace
        from types import SimpleNamespace
        o = work.outlook
        tool = request["tool"]
        if (not o or not self.current(brain.resident,o) or o.scene.uid not in self.measured
                or tool not in self.tools and tool!="keys"):
            return
        action = es.action(tool,args,references=refs,permitted=True,available=True)
        query = model.inputs(o.state,action,o.scene,o.at)
        proposal = SimpleNamespace(uid=work.uid,outlook=replace(o,tool=tool,query=query),
                                   snapshot=dict(work.snapshot,prospect=bound))
        self.estimate(brain,proposal,now)

    def current(self,cursor,o):
        return cursor.meaning is self and o.version==self.seal and o.generation==cursor.generation
