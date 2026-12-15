"""Bind learned impressions to the *existing* study, evidence and motor transaction.

The trained part sees bounded tuples and a tensor. History accesses, revision
checks, motor dispatch and observed outcomes stay on the owner's side. No
database handle or vocabulary of services is available inside the adapter.
"""
from dataclasses import dataclass,replace
import json
import math

from safetensors import safe_open
import torch

from . import backbone,exchange,theory
from .basis import Record,name,timepoint
from .conjecture import canonical,digest
from .exchange import Frozen,Impression,Link,fields,forecast_text,report
from .world_loop import QueryBasis,fingerprint


@dataclass(frozen=True)
class View:
    title: str
    fields: tuple
    first: tuple
    offered: tuple


@dataclass(frozen=True)
class Ground:
    uid: str
    context: str
    at: int
    initial: str
    confirmed: tuple
    latent: Impression
    stamp: str
    version: int
    origins: frozenset

    def check(self,history):
        active(history,self.uid,self.at)
        if later_results(history,self.context,self.at,self.version,self.origins):
            raise ValueError("a new observation requires an updated impression")


def later_results(history,context,at,version,origins):
    """Inspect the new receipts' envelopes, never decode old observations for a latent read."""
    for event in history.events[version:]:
        if event.speaker==theory.STAMP and event.origin not in origins:
            tag,where,*rest = json.loads(event.content)
            if (tag=="trial" and where==context and history.available(event.uid,at) is not None
                    and history.available(rest[0],at) is not None):
                return True
    return False


def active(history,key,at):
    node = history.available(name(key),at)
    if node is None:
        raise ValueError("missing or withdrawn source")
    return node


def receipt(history,context,key,at):
    event = active(history,key,at)
    where,subject,result = theory.data(event,"trial")
    if where!=context or type(result)!=bool:
        raise ValueError("different trial or absent outcome")
    return event,subject,result


def display(history,context,initial,targets):
    """Use only the offered references. Do not recover older inputs by scanning the log."""
    problem,at = theory.fieldwork(history,context)
    _,anchor,ok = receipt(history,context,initial,at)
    if (not ok or not 1<=len(targets)<=12 or len(set(targets))!=len(targets) or anchor in targets):
        raise ValueError("a confirmed entry followed by distinct alternatives is required")
    first = theory.row(history,context,at,anchor)
    choices = tuple(theory.row(history,context,at,x) for x in targets)
    return View(problem.action,problem.fields,first,choices),at,tuple([context,initial,anchor,*targets])


def source(history,context,initial,confirmed):
    _,at = theory.fieldwork(history,context)
    prior = active(history,initial,at)
    seen = {prior.origin}
    targets = []
    results = []
    for uid in confirmed:
        entry,row,result = receipt(history,context,uid,at)
        if entry.origin in seen:
            raise ValueError("reused observational support")
        seen.add(entry.origin)
        targets.append(row)
        results.append(result)
    view,at,parents = display(history,context,initial,targets)
    return view,tuple(results),at,parents+tuple(confirmed)


def read_adapter(path,base,device):
    """Load data only. A new format or representation requires an explicit migration."""
    if path.stat().st_size>131072 or path.is_symlink():
        raise ValueError("unexpected adapter")
    net = Link()
    with safe_open(str(path),framework="pt",device="cpu") as file:
        meta = file.metadata()
        if (not meta or meta.get("revision")!=base or meta.get("interface")!=backbone.file_id(exchange.__file__)
                or set(file.keys())!=set(net.state_dict())):
            raise ValueError("incompatible interface or language model")
        data = {k:file.get_tensor(k) for k in file.keys()}
    for k,value in net.state_dict().items():
        t = data[k]
        if value.shape!=t.shape or t.dtype!=value.dtype or not torch.isfinite(t).all():
            raise ValueError("invalid adapter parameter")
    net.load_state_dict(data)
    return net.requires_grad_(False).eval().to(device)


class Linked:
    """Shares the semantic backbone with interpretation and theory search in one Session."""
    def __init__(self,reader,path):
        self.reader = reader
        self.revision = reader.revision
        self.api = Frozen(reader.processor,reader.model)
        self.net = read_adapter(path,reader.spec["revision"],self.api.device)
        self.version = digest([reader.spec["revision"],backbone.file_id(exchange.__file__),
                               backbone.file_id(path),backbone.file_id(__file__)])

    def __call__(self,query):
        return self.reader(query)

    @torch.inference_mode()
    def write(self,view,outcomes,style):
        state = torch.zeros((1,len(view.fields),exchange.WIDTH),device=self.api.device)
        for i,ok in enumerate(outcomes):
            current = self.api.see(fields(view,i,style))[None]
            state = self.net.remember(state,current,torch.tensor([ok],device=state.device))
        return Impression(view.fields,state.clone(),self.version)

    @torch.inference_mode()
    def predict(self,impression,view,style,mode,older=""):
        """No history, earlier tokens, prompt cache or possible answers are accepted here."""
        if bool(older)!=(mode in ("retrieval","structured","combined")):
            raise ValueError("unexpected access to old text")
        n = len(view.offered)
        queries = [forecast_text(view,j,older,style) for j in range(n)]
        if mode in ("retrieval","structured","empty"):
            margin = self.api.forward(queries)[0]
            pred = None
            language = margin
        elif mode in ("cut","latent","combined","forecast"):
            old = impression.select(view.fields,self.version)
            now = torch.stack([self.api.see(fields(view,j,style)) for j in range(n)])
            pred,z = self.net.anticipate(old.expand(n,-1,-1),now,read=mode!="cut")
            language = self.api.read(self.net,z,queries) if mode!="forecast" else None
            margin = pred if language is None else (language+pred)*.5
        else:
            raise ValueError("unknown read mode")
        def probs(x):
            return None if x is None else x.sigmoid().tolist()
        return dict(success=probs(margin),language=probs(language),forecast=probs(pred))


@dataclass(frozen=True)
class Applied(QueryBasis):
    needs_binding = True
    earlier: str
    earlier_at: int
    contexts: tuple
    version: int
    targets: tuple
    selected: int
    past_origins: frozenset
    current_origins: frozenset

    def changed(self,old,current):
        if super().changed(old,current) or current.available(self.earlier,self.earlier_at) is None:
            return True
        return (later_results(current,self.contexts[0],self.earlier_at,self.version,self.past_origins)
                or later_results(current,self.contexts[1],self.at,self.version,self.current_origins))


class Workspace:
    """Bounded derived materialization. Rebuild only by replaying the same historical writes."""
    def __init__(self,capacity=12):
        if type(capacity)!=int or not 1<=capacity<=32:
            raise ValueError("invalid capacity")
        self.capacity = capacity
        self.live = {}

    def retain(self,loop,reader,uid,now,context,initial,confirmed,style):
        if (not hasattr(reader,"write") or type(confirmed) not in (list,tuple) or not 1<=len(confirmed)<=12
                or loop.history.read(name(uid)) is not None or type(style)!=int or style not in (0,1)):
            raise ValueError("need a new reference and an active writer")
        view,results,at,parents = source(loop.history,context,initial,confirmed)
        observations = theory.measurements(loop.history,context)
        if tuple(x.uid for x in observations)!=(initial,*confirmed):
            raise ValueError("the impression must cover all current receipts in their observed order")
        memory = reader.write(view,results,style)
        state = memory.select(view.fields,reader.version)
        if not torch.isfinite(state).all() or state.dtype!=torch.float32:
            raise ValueError("invalid impression")
        stamp = fingerprint(state)
        values = dict(adapter=reader.version,state=stamp,bytes=state.numel()*state.element_size(),
                      sources=len(results),style=style)
        event = Record(uid,uid,timepoint(now),("self",),"derived",
                       canonical(["impression",context,values]),based_on=parents,speaker=theory.STAMP)
        loop.commit(event)
        while len(self.live)>=self.capacity:
            del self.live[next(iter(self.live))]
        self.live[uid] = Ground(uid,context,at,initial,tuple(confirmed),memory,stamp,
                                loop.history.version,frozenset(x.origin for x in observations))
        return dict(values,uid=uid,version=loop.history.version)

    def anticipate(self,loop,reader,ticket,uid,context,initial,targets,style,mode):
        item = loop.check(ticket)
        ground = self.live.get(name(uid))
        if (not hasattr(reader,"predict") or ground is None or ground.latent.revision!=reader.version
                or fingerprint(ground.latent.state)!=ground.stamp):
            raise ValueError("evicted, modified or incompatible impression")
        history = loop.history
        ground.check(history)
        if (item.query is not None or item.alternatives is not None or type(targets) not in (tuple,list)
                or len(item.predictions)!=len(targets) or style not in (0,1)):
            raise ValueError("one pending choice per observed offer required")
        view,at,deps = display(history,context,initial,targets)
        first = active(history,initial,at)
        current_origins = frozenset((first.origin,))
        if (context==ground.context or history.positions[context]<ground.version
                or later_results(history,context,at,history.positions[context],current_origins)):
            raise ValueError("expected a fresh observed table after the memory was written")
        older = ""
        if mode in ("retrieval","structured","combined"):
            prior,outcomes,_,_ = source(history,ground.context,ground.initial,ground.confirmed)
            older = report(prior,outcomes,"retrieval" if mode=="retrieval" else "structured")
        result = reader.predict(ground.latent,view,style,mode,older)
        scores = result["success"]
        if len(scores)!=len(targets) or not all(math.isfinite(p) and 0<=p<=1 for p in scores):
            raise ValueError("incomplete predictions")
        selected = max(range(len(scores)),key=scores.__getitem__)
        basis = Applied(at,deps,(),uid,ground.at,(ground.context,context),
                        history.version,tuple(targets),selected,ground.origins,current_origins)
        loop.pending = replace(item,query=basis)
        return dict(**result,choice=selected,source=uid,adapter=reader.version,mode=mode,
                    old_text=bool(older),view=tuple(targets),version=history.version)
