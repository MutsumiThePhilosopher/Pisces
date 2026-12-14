"""The single resident owner shared by semantic reading and file inquiry.

Only current text, visible affordances, monotone delays, permissions and
selected receipts are admitted. The examiner and its calendar are external.
All effects go through the same foreground owner. Persistence is delegated
to the original Loop plus a small, versioned extension.
"""
from dataclasses import asdict,dataclass,replace
from hashlib import sha256
import json
import math
from pathlib import Path
from threading import Event,get_ident

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from . import continuity,duplex,inquiry,inquiry_fit,joint,question_bank,texture
from .backbone import file_id
from .continuity import fingerprint
from .discovery_tools import Probe
from .duplex import Coordinator,Incoming,Proposal,Work
from .relay import Loop,Models,Result
from .service import Status


@dataclass(frozen=True)
class Bundle:
    models: Models
    predict: object
    observer: object
    bank: torch.Tensor
    workspace: joint.Workspace
    signature: str

    @classmethod
    def mount(cls,args):
        original = Models.read(args.adapter,args.table,args.tokenizer,args.resolver,
                               args.inquiry,args.service,args.reasoning)
        model_id = dict(resident=original.contract,reasoning=file_id(args.reasoning),
                        forecast=file_id(args.forecast),filter=file_id(args.filter),
                        surface=file_id(texture.__file__),processor=file_id(joint.__file__))
        observer,bank,_ = inquiry_fit.restore(args.filter,args.forecast)
        predict = question_bank.actor(args.forecast)
        with safe_open(args.workspace,framework="pt") as f:
            cfg = json.loads(f.metadata()["study"])
        if cfg["training"]["model"]!=model_id or cfg["training"]["split"]!="fit":
            raise ValueError("incompatible workspace and perception")
        workspace = joint.Workspace(original.stream.decoder.c)
        workspace.load_state_dict(load_file(args.workspace))
        workspace.eval().requires_grad_(False)
        if any(not torch.isfinite(p).all() for p in workspace.parameters()):
            raise ValueError("invalid parameters")
        bind = [model_id,file_id(args.workspace),file_id(__file__),file_id(inquiry.__file__),
                file_id(duplex.__file__),file_id(continuity.__file__)]
        signature = sha256(json.dumps(bind,sort_keys=True).encode()).hexdigest()
        enhanced = texture.WithTexture(original.stream,"surface")
        models = replace(original,stream=enhanced,contract=signature)
        return cls(models,predict,observer,bank,workspace,signature)


@dataclass(frozen=True)
class Condition:
    learn: bool = True
    research: str = "value"
    archive: bool = True
    cost_sensitive: bool = True
    broadcast: bool = True
    read: bool = True
    revise: bool = True
    plain: bool = False
    relative: bool = True
    feedback: bool = True

    def __post_init__(self):
        if self.research not in ("value","quiet","random","info","contrast","forced"):
            raise ValueError("unrecognized inquiry policy")


@dataclass(frozen=True)
class Awaiting:
    mode: str
    index: int
    reference: int
    row: torch.Tensor


@dataclass(frozen=True)
class Reading:
    serial: int
    version: int
    page: int
    forecast: tuple
    scores: torch.Tensor


def summary(r):
    return dict(word=r.word,page=r.page,chance=list(r.prediction),confidence=r.certainty)


def probes(rows):
    if not isinstance(rows,(list,tuple)) or len(rows)>12:
        raise ValueError("bounded inquiry alternatives")
    return [Probe(*x) for x in rows]


class Resident(Coordinator):
    """One Loop, one foreground lease, one event clock and one tool state."""
    def __init__(self,bundle,condition=Condition()):
        self.time = 0.
        super().__init__(bundle.models,1,lambda:self.time)
        self.bundle = bundle
        self.arm = condition
        self.tool = torch.zeros(1,7,bundle.observer.width)
        self.pending = None
        self.receipts = 0
        self.tried = False
        self.attempted = False
        self.proposal = None
        self.revised = None
        self.reading = None
        self.exposure = None
        self.completed = 0

    @property
    def loop(self):
        return self.loops[0]

    @property
    def life(self):
        return self.loop.life

    def step(self,seconds):
        if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 0<=seconds<=1.e8:
            raise ValueError("bad interval")
        self.time += seconds
        self._tick()
        if self.life.pending is None:
            self.pending = None
        if self.current is None:
            self.proposal = self.revised = None
            self.reading = None

    def _available(self):
        if (get_ident()!=self.owner or not self.active[0] or self.current is not None or
                self.life.pending is not None or self.pending is not None or self.exposure is not None):
            raise PermissionError("another action is pending or authorization has ended")

    def notice(self,number,text,seconds,permitted=False):
        self.step(seconds)
        if (not self.active[0] or type(text)!=str or not text or len(text)>256
                or type(permitted)!=bool):
            raise PermissionError("invalid delivery")
        changed = self.loop.observe(number,text,0.,permitted)
        if changed:
            self.pending = None
            self.discard(self.current)
            self.proposal = self.revised = None
            self.reading = None
        return changed

    def revoke(self,number):
        dispatched = self.accept(Incoming(0,number,None))
        self.pending = self.proposal = self.revised = self.reading = None
        return dispatched.accepted

    def _learn(self,p,receipt,reopened=False):
        if type(receipt)!=bool or type(reopened)!=bool or p.shape!=(7,):
            raise ValueError("one observation with a bound forecast")
        inquiry.check(p[None])
        if self.arm.learn:
            row = inquiry.features(p[None],torch.tensor([receipt]),torch.tensor([reopened]))
            _,result = self.bundle.observer.step(row.reshape(7,1,7),self.tool)
            self.tool = result.detach().clone()
        self.receipts += 1

    def practice(self,history):
        """Read a stream of prior observable (path, expression, result, reopen) tuples."""
        self._available()
        if self.life.marks or self.receipts or len(history)!=16:
            raise ValueError("practice precedes the first notice")
        attempts = [Probe(a,b) for a,b,_,_ in history]
        rows = self.bundle.predict(attempts)
        if any(type(x)!=bool for record in history for x in record[2:]):
            raise ValueError("invalid receipts")
        for p,(_,_,actual,reopened) in zip(rows,history,strict=True):
            self._learn(p,actual,reopened)
        return self.receipts

    def _begin(self,mode,index,row,ttl):
        slots = self.life.rights()[0].nonzero(as_tuple=True)[0].tolist()
        if len(slots)!=1:
            raise PermissionError("need exactly one current file capability")
        ticket = self.life.propose(slots[0],ttl)
        self.pending = Awaiting(mode,index,ticket.sequence,row.clone())
        return ticket.sequence

    def investigate(self,candidates,random_slot,price=.0125):
        self._available()
        if self.tried or self.attempted:
            raise PermissionError("only one optional experiment")
        options = probes(candidates)
        self.tried = True
        if self.arm.research=="quiet" or not options or not self.life.rights().any():
            return None
        x = self.bundle.predict(options)
        reader = self.bundle.observer
        mass = reader.mass(self.tool)[0]
        outlook = self.bundle.workspace.read(self.loop.net,self.life.state,self.tool)
        value = float(outlook.value[0,0])
        h = inquiry.estimate(mass,x,self.bundle.bank,reader,self.tool)
        if self.arm.research=="random":
            if type(random_slot)!=int or not 0<=random_slot<len(x):
                raise ValueError("random control outside range")
            index = random_slot
        elif self.arm.research=="info":
            index = int(h.info.argmax())
        elif self.arm.research=="contrast":
            pair = mass[:-1].topk(2).indices
            index = int((x[:,pair[0]]-x[:,pair[1]]).abs().argmax())
        elif self.arm.research=="forced":
            index = int(h.value.argmax())
        else:
            # Estimate the utility for one upcoming file, using no future
            # task list. The expected effect of the file is learned jointly.
            index = inquiry.select(h._replace(value=h.value*value/6.),price)
        if index is None:
            return None
        serial = self._begin("probe",index,x[index],4.)
        return dict(serial=serial,index=index,probability=float(h.p[index]),
                    worth=value,expected=float(h.value[index])*value/6.)

    def seek(self,methods,fee):
        self._available()
        choices = probes(methods)
        if (self.attempted or len(choices)!=2 or choices[0].target!=choices[1].target
                or choices[0]==choices[1] or type(fee) not in (int,float) or not 0<=fee<=1):
            raise ValueError("one pair of visible methods")
        self.attempted = True
        x = self.bundle.predict(choices)
        out,chance,preference = self.bundle.workspace.offers(
            self.loop.net,self.bundle.observer,self.life.state,self.tool,x[None],torch.tensor([float(fee)]))
        index = int((preference if self.arm.cost_sensitive else chance).argmax())
        if not self.life.rights().any():
            index = 2
        key = None if index==2 else self._begin("read",index,x[index],5.)
        return dict(serial=key,index=index,chance=chance[0].tolist(),
                    worth=float(out.value[0,0]),margin=preference[0].tolist())

    def delivered(self,serial,found,seconds,number=None,text=None):
        self.step(seconds)
        due = self.pending
        if (due is None or type(serial)!=int or serial!=due.reference
                or not self.active[0] or not self.life.allowed(self.life.pending)):
            return "obsolete"
        content = due.mode=="read" and found is True
        if ((type(found)!=bool and found is not None)
                or (content and (not isinstance(text,str) or not text or len(text)>256 or type(number)!=int))
                or (not content and (text is not None or number is not None))):
            raise ValueError("receipt and delivery disagree")
        ticket = self.life.pending
        if content and self.arm.archive:
            state = self.loop.returned(ticket,0.,Status.RETURNED,number,text)
        else:
            # A search miss is a binary observation about the tool, never
            # a new statement about a date. The evidence stream stays clean.
            kind = Status.TIMEOUT if found is None else Status.REJECTED
            state = self.loop.returned(ticket,0.,kind)
        self.pending = None
        if state in ("repeat","expired","obsolete"):
            return state
        if found is not None:
            self._learn(due.row,found)
        return "timeout" if found is None else "read" if content and self.arm.archive else "observed"

    def think(self,questions):
        if not self.active[0] or self.pending or not self.life.marks:
            raise PermissionError("inactive or unresolved activity")
        if not 1<=len(questions)<=5 or any(not isinstance(x,str) or not 0<len(x)<=256 for x in questions):
            raise ValueError("bounded late questions")
        q = self.loop.stream.vector(questions,question=True)[None]
        h = self.life.state
        if self.arm.plain:
            estimate = self.loop.net(h,q)
        else:
            estimate = self.bundle.workspace(self.loop.net,h,self.tool,q,broadcast=self.arm.broadcast,
                                             time=self.arm.relative)
        return estimate

    def preview(self,questions):
        out = self.think(questions)
        return [summary(Result.decode(self.loop.net,z[None])) for z in out.context[0]]

    def begin(self,text,worker=None):
        self._available()
        self._tick()
        result = self.think([text])
        z = result.context[:,0].detach().clone()
        self.sequence += 1
        work = Work(self.sequence,0,self.life.version,self.time+60.,text,z,Event())
        self.current = work
        local = Result.decode(self.loop.net,z)
        if worker is None:
            suggestion = Proposal(local,local.word,z)
        else:
            source = work if self.arm.read else replace(work,view=torch.zeros_like(z))
            guess = worker(source).proposal
            if guess is None:
                self.discard(work)
                return None
            if self.arm.revise:
                suggestion = guess
            else:
                suggestion = Proposal(replace(local,word=guess.result.word,certainty=guess.result.certainty),
                                      guess.forced,z)
        self.proposal = suggestion
        self.reading = Reading(work.sequence,work.version,suggestion.result.page,
                               suggestion.result.prediction,result.scores[:,0].detach().clone())
        return dict(serial=work.sequence,version=work.version,primary=summary(suggestion.result),
                    constrained=suggestion.forced,local=summary(local),working=fingerprint(z),
                    revised=fingerprint(suggestion.revised))

    def release(self,reference,perform):
        if (self.current is None or reference!=self.current.sequence or
                type(reference)!=int or self.proposal is None):
            return None
        action = self.proposal
        self.proposal = self.revised = None
        reading = self.reading
        self.reading = None
        def accepted(channel,page):
            if reading is None or reading.page!=page:
                raise ValueError("no locked forecast")
            self.exposure = reading
            return perform(channel,page)
        return self.commit(self.current,action,accepted)

    def observed_page(self,serial,opened,rows):
        """Use only the actual selected page. Keep pre-action history unchanged.

        A receipt weights the original candidate sources by agreement with
        the learned page likelihoods. It cannot reveal a different page.
        Apply only a posterior displacement to W, preserving native edits.
        """
        p = self.exposure
        if type(serial)!=int or p is None or p.serial!=serial:
            return None
        if (type(opened)!=bool or opened!=(p.page<7) or
                (opened and (type(rows)!=int or rows not in (0,1))) or
                (not opened and rows is not None)):
            raise ValueError("outcome does not match the committed page")
        self.exposure = None
        self.completed += 1
        stale = p.version!=self.life.version or not self.active[0] or self.loop.published is None
        if not opened or stale:
            return dict(applied=False,surprise=None,change=0.,stale=stale)
        chance = p.forecast[p.page]
        surprise = -math.log2(max(1.e-7,chance if rows else 1.-chance))
        if not self.arm.feedback:
            return dict(applied=False,surprise=surprise,change=0.,stale=False)
        h = self.life.state
        _,meaning = self.loop.net.unpack(h[:,:,:-2])
        values = self.loop.net.values(meaning)*h[:,:,-1:]
        predicted = self.loop.net.predict(values)[0,:,p.page].sigmoid()
        likelihood = (predicted if rows else 1.-predicted).clamp_min(1.e-4)
        prior = (p.scores/2.).softmax(-1)
        after = torch.nn.functional.normalize(prior*likelihood[None],p=1,dim=1)
        correction = (after-prior)@values[0]
        self.loop.published = (self.loop.published+correction).detach()
        return dict(applied=True,surprise=surprise,change=float(correction.norm()),stale=False)

    def consequence(self,codes):
        if (self.current is not None or not self.active[0] or self.loop.published is None
                or self.exposure is not None):
            raise PermissionError("no accepted decision")
        r,steps = self.loop.follow(codes)
        return dict(result=summary(r),steps=steps)

    def signature(self):
        return dict(owner=self.bundle.signature,clock=self.time,version=self.life.version,
                    evidence=fingerprint(self.life.state),cycles=self.life.internal,
                    state=self.life.digest(),tool=fingerprint(self.tool),observed=self.receipts,
                    last=fingerprint(self.loop.published) if self.loop.published is not None else None,
                    active=self.active[0],attempts=self.attempts,ready=self.current is not None,
                    exposed=self.exposure is not None,settled=self.completed,
                    waiting=asdict(self.pending)|{"row":fingerprint(self.pending.row)}
                    if self.pending is not None else None)

    def checkpoint(self,path):
        if (self.current is not None or self.proposal is not None or self.exposure is not None
                or get_ident()!=self.owner):
            raise PermissionError("a non-committed calendar action cannot be saved")
        if (self.life.pending is None)!=(self.pending is None):
            raise ValueError("missing evidence binding")
        path = Path(path)
        manifest = self.loop.save(path)
        record = dict(arm=asdict(self.arm),signature=self.signature(),timeline=manifest,
                      tried=self.tried,attempted=self.attempted,sequence=self.sequence)
        values = dict(tool=self.tool.contiguous())
        if self.pending:
            values["pending"] = self.pending.row.contiguous()
        state = path/"owner.safetensors"
        save_file(values,state,metadata={"record":json.dumps(record,allow_nan=False,sort_keys=True)})
        return file_id(state)

    @classmethod
    def recover(cls,bundle,path,digest):
        path = Path(path)
        state = path/"owner.safetensors"
        if state.stat().st_size>8192 or file_id(state)!=digest:
            raise ValueError("changed owner record")
        with safe_open(state,framework="pt") as f:
            record = json.loads(f.metadata()["record"])
            check = record["signature"]
            if check["owner"]!=bundle.signature:
                raise ValueError("different owner")
            pending = check["waiting"]
            if set(f.keys())!=({"tool","pending"} if pending else {"tool"}):
                raise ValueError("incorrect state geometry")
            actor = cls(bundle,Condition(**record["arm"]))
            actor.loops[0] = Loop.resume(bundle.models,path,record["timeline"])
            z = f.get_tensor("tool")
            if z.shape!=actor.tool.shape or z.dtype!=torch.float32 or not torch.isfinite(z).all():
                raise ValueError("invalid neural state")
            actor.tool = z.clone()
            if pending:
                p = f.get_tensor("pending")
                if (p.shape!=(7,) or p.dtype!=torch.float32 or not actor.life.pending or
                        pending["reference"]!=actor.life.pending.sequence or
                        pending["mode"] not in ("read","probe") or not check["active"]):
                    raise ValueError("invalid pending attachment")
                inquiry.check(p[None])
                actor.pending = Awaiting(pending["mode"],pending["index"],pending["reference"],p.clone())
            if (actor.life.pending is not None)!=(pending is not None):
                raise ValueError("unbound ticket")
        actor.time = actor.last = check["clock"]
        actor.active[0] = check["active"]
        actor.receipts = check["observed"]
        actor.attempts = check["attempts"]
        actor.completed = check["settled"]
        actor.sequence = record["sequence"]
        actor.tried,actor.attempted = record["tried"],record["attempted"]
        if (not math.isclose(actor.time,actor.life.seconds,abs_tol=1.e-7) or
                actor.signature()!=check):
            raise ValueError("incomplete restore")
        return actor
