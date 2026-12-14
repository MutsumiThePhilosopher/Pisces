"""One resident, bounded, single-writer loop over observed activity.

The environment supplies text, transient event handles, measured intervals,
permissions and selected receipts only. Its answer key and alternative
outcomes are not arguments to this module. There are no external actions.
"""
from dataclasses import dataclass,replace
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import idle_fit,consult_fit,reasoning_fit
from .backbone import file_id
from .consult import Cost,expected,perceive,plan
from .continuity import Life,Mark
from .feedback import Disclosure,Feedback,estimates
from .initiative import choose,encode
from .reasoning import Inputs
from .recheck import judgments
from .resident import Resident
from .service import Status


@dataclass(frozen=True)
class Models:
    stream: object
    curiosity: object
    forecast: object
    reasoning: object
    contract: str

    @classmethod
    def read(cls,adapter,table,tokenizer,resolver,inquiry,service,reasoning):
        stream = Resident(adapter,table,tokenizer,resolver)
        curiosity,_ = idle_fit.restore(inquiry,resolver)
        forecast,_ = consult_fit.restore(service,resolver)
        thought,_ = reasoning_fit.restore(reasoning,resolver)
        weights = [stream.identity,*(file_id(p) for p in (resolver,inquiry,service,reasoning))]
        sources = [file_id(Path(__file__).with_name(name+".py")) for name in (
            "resident","relay","continuity","feedback","plastic","consult","initiative","reasoning",
            "centered","slate","recheck","lexicon","familiar")]
        key = hashlib.sha256(json.dumps([weights,sources],sort_keys=True).encode()).hexdigest()
        return cls(stream,curiosity,forecast,thought,key)


@dataclass(frozen=True)
class Result:
    word: int
    prediction: tuple
    page: int
    certainty: float

    @classmethod
    def decode(cls,reader,z):
        word,pages,action = judgments(reader,z)
        confidence = reader.word(z).softmax(-1).amax(-1)
        return cls(word.item(),tuple(pages[0].tolist()),action.item(),confidence.item())

    def choices(self):
        return self.word,tuple(p>.5 for p in self.prediction),self.page


@dataclass(frozen=True)
class Inspection:
    choice: object
    request: object
    view: torch.Tensor
    query: torch.Tensor
    guess: Result
    prior: float
    expected_s: float
    status: tuple


@dataclass(frozen=True)
class Decision:
    version: int
    expiry: float
    outcome: Result
    status: Status
    changed: bool
    working: torch.Tensor


def links(anchor,codes):
    """A chain of public relation handles, empty except for its root.

    There is no day arithmetic here. The meaning of each handle is learned
    by an offline operator, and the requested row must be computed.
    """
    if (not codes or len(codes)>6 or anchor.ndim!=2 or anchor.shape[0]!=1
            or any(type(k)!=int or not 0<=k<5 for k in codes)):
        raise ValueError("bad activity linkage")
    n = 1+len(codes)
    z = anchor.new_zeros(1,n,anchor.size(1))
    z[:,0] = anchor
    observed = torch.arange(n)[None]==0
    predecessors = (torch.arange(n)-1).clamp_min(0)[None]
    return Inputs(z,observed,predecessors,torch.tensor([[0,*codes]]))


class Loop:
    """Bounded activity state and a cross-activity feedback memory."""
    def __init__(self,models,mode="scalar",cost=Cost(epistemic=0.)):
        self.models = models
        self.mode = mode
        self.cost = cost
        self.stream = models.stream
        self.net = self.stream.decoder
        self.life = Life(self.net.memory,models.contract)
        self.trust = Feedback(self.net.c.hidden,mode)
        self.held = None
        self.decision = None
        self.published = None
        self.operations = 0

    def new_activity(self,gap):
        # Independent, newly opened workspaces. The bounded trust trace,
        # operation counter and physical clock continue; no old text carries.
        if self.held or self.decision or self.life.pending or self.trust.last_issue is not None:
            raise ValueError("unsettled activity")
        if not math.isfinite(gap) or gap<0:
            raise ValueError("time")
        self.trust.age(gap)
        prior = self.life
        self.life = Life(self.net.memory,self.models.contract)
        self.life.seconds = prior.seconds+gap
        self.life.version = prior.version+1
        self.life.internal = prior.internal
        self.life.sequence = prior.sequence
        self.published = None

    def _cancel(self):
        if self.held or self.decision:
            ticket = self.trust.last_issue
            if ticket is None:
                raise ValueError("no open proposal")
            status = Status.REJECTED if ticket.route else Status.NOT_STARTED
            self.trust.settle(ticket,Disclosure(status,False,False,None))
            self.held = self.decision = None
        self.published = None

    def observe(self,identity,text,dt,allowed):
        vector = self.stream.vector([text])[0]
        if self.life.observe(Mark(identity,"observation",allowed),vector,dt):
            self.trust.age(dt)
            self._cancel()
            return True
        return False

    def wait(self,dt):
        self.life.advance(dt)
        self.trust.age(dt)
        if ((self.decision and self.life.seconds>self.decision.expiry) or
                (self.held and self.held.request and not self.life.allowed(self.held.request))):
            self._cancel()

    def revoke(self,targets):
        self.life.revoke(targets)
        self._cancel()

    def _free(self):
        if self.life.pending or self.held or self.decision or self.trust.last_issue is not None:
            raise ValueError("one active proposal allowed")

    def volunteer(self,price=.15,*,selection=None):
        self._free()
        signals = encode(self.net,self.life.state,self.life.rights())
        if selection is None:
            scores = self.models.curiosity(signals).estimate()
            selection = int(choose(scores,signals.permitted,price).item())
        if selection==-1:
            return None
        return self.life.propose(selection,5.)

    def returned(self,ticket,dt,status,event=None,text=None):
        if not self.life.allowed(ticket):
            return "obsolete"
        if status==Status.RETURNED:
            if event is None or text is None:
                raise ValueError("missing reply")
            mark = Mark(event,"receipt",False)
            vector = self.stream.vector([text])[0]
            stage = "received"
        elif status in (Status.TIMEOUT,Status.REJECTED) and text is None and event is None:
            mark = vector = None
            stage = "timeout" if status==Status.TIMEOUT else "rejected"
        else:
            raise ValueError("unsupported receipt")
        result = self.life.settle(ticket,stage,dt,mark,vector)
        self.trust.age(dt)
        return result

    def recall(self,text):
        q = self.stream.vector([text],question=True)
        return self.net(self.life.state,q[:,None]).context[:,0]

    def ask(self,text,meter,uncovered,*,checking=True):
        self._free()
        query = self.stream.vector([text],question=True)
        state = self.life.state
        raw = self.net(state,query[:,None])
        # Looking up the most relevant notice may fail if the actor chose
        # the wrong one. There is no automatic redirect to a correct source.
        slot = raw.scores[0,0].argmax().item()
        permitted = bool(self.life.rights()[0,slot]) and checking
        if not permitted:
            meter = replace(meter,permitted=(False,False))
        z,view = perceive(self.net,state,query[:,None],torch.tensor([uncovered]),[meter])
        predictions = expected(self.models.forecast(view),view)
        intent = plan(predictions,view.permitted,self.cost)
        stats = estimates(predictions,intent,view.permitted,self.cost)
        key = self.net.questions(query[:,-self.net.c.rank:])[0].detach().numpy()
        ticket = self.trust.propose(stats,0,key,view.time[0,2].item())
        request = self.life.propose(slot,meter.timeout) if ticket.route else None
        i = ticket.route-1
        self.held = Inspection(ticket,request,z,query,Result.decode(self.net,z),float(predictions.prior[0]),
                               float(predictions.seconds[0,i]) if ticket.route else 0.,
                               tuple(predictions.status[0,i].tolist()) if ticket.route else (1.,0.,0.,0.))
        return self.held

    def answer(self,inspection,response,event=None):
        if inspection is None or inspection is not self.held:
            return None
        ticket = inspection.choice
        z = inspection.view
        accepted = False
        if ticket.route:
            status = self.returned(inspection.request,response.elapsed,response.status,event,response.text)
            if status in ("expired","obsolete"):
                self._cancel()
                return None
            if status=="received" and ticket.adopt:
                updated = self.net(self.life.state,inspection.query[:,None]).context[:,0]
                if Result.decode(self.net,updated).page!=inspection.guess.page:
                    z = updated
                    accepted = True
        elif response.status!=Status.NOT_STARTED or event is not None:
            raise ValueError("response for an unissued lookup")
        self.decision = Decision(self.life.version,self.life.seconds+4.,Result.decode(self.net,z),
                                 response.status,accepted,z)
        self.held = None
        return self.decision

    def eligible(self,decision):
        return (decision is not None and decision is self.decision and decision.version==self.life.version
                and decision.expiry>=self.life.seconds)

    def settle(self,decision,opened,rows,seconds):
        if not self.eligible(decision):
            raise ValueError("stale page decision")
        if opened!=(decision.outcome.page!=7):
            raise ValueError("execution did not match the decision")
        report = Disclosure(decision.status,decision.changed,opened,rows)
        if not math.isfinite(seconds) or not 0<=seconds<=1.e8:
            raise ValueError("invalid elapsed time")
        self.trust.settle(self.trust.last_issue,report)
        self.decision = None
        self.wait(seconds)
        self.published = decision.working.detach().clone()
        self.operations += int(opened)

    def follow(self,codes,limit=None,alternative=None):
        """Read an already published view, with explicit intervention hooks."""
        if self.published is None:
            raise ValueError("no settled plan")
        state = self.published if alternative is None else alternative
        inputs = links(state,codes)
        model = self.models.reasoning
        if limit is None:
            guess,used = model.adaptive(self.net,inputs,torch.tensor([len(codes)]))
            steps = used.item()
            word,pages,action = guess[:3]
        else:
            guess,_ = model(self.net,inputs,limit)
            word,pages,action = [v[:,-1] for v in guess[:3]]
            steps = limit
        self.life.think(steps)
        return Result(word.argmax(1).item(),tuple(pages.sigmoid()[0].tolist()),
                      action.argmax(1).item(),word.softmax(1).max().item()),steps

    def save(self,root):
        if self.trust.last_issue or self.held or self.decision or self.trust.pending is not None:
            raise ValueError("snapshot only at service boundaries")
        root = Path(root)
        root.mkdir(mode=0o700,exist_ok=False)
        sent = self.life.save(root/"timeline.safetensors")
        other = root/"coordination.safetensors"
        info = dict(timeline=sent,contract=self.models.contract,mode=self.mode,operations=self.operations,
                    updates=self.trust.updates,cost=vars(self.cost))
        values = dict(memory=torch.from_numpy(self.trust.memory.f.copy()))
        if self.published is not None:
            values["published"] = self.published.contiguous().clone()
        save_file(values,str(other),metadata={"record":json.dumps(info,sort_keys=True,allow_nan=False)})
        return file_id(other)

    @classmethod
    def resume(cls,models,root,expected_hash):
        root = Path(root)
        file = root/"coordination.safetensors"
        if file_id(file)!=expected_hash:
            raise ValueError("checkpoint mismatch")
        with safe_open(file,framework="pt") as f:
            meta = json.loads(f.metadata()["record"])
            if meta["contract"]!=models.contract or set(f.keys()) not in ({"memory"},{"memory","published"}):
                raise ValueError("incompatible running state")
            price = meta["cost"]
            price["press"] = tuple(price["press"])
            agent = cls(models,meta["mode"],Cost(**price))
            agent.life = Life.load(root/"timeline.safetensors",agent.net.memory,models.contract,meta["timeline"])
            m = f.get_tensor("memory")
            if m.shape!=agent.trust.memory.f.shape or m.dtype!=torch.float32 or not torch.isfinite(m).all():
                raise ValueError("corrupt trust")
            agent.trust.memory.f[:] = m.numpy()
            agent.trust.updates = meta["updates"]
            agent.operations = meta["operations"]
            if "published" in f.keys():
                z = f.get_tensor("published").clone()
                if z.shape!=(1,agent.net.c.hidden) or not torch.isfinite(z).all() or z.dtype!=torch.float32:
                    raise ValueError("corrupt workspace")
                agent.published = z
        return agent
