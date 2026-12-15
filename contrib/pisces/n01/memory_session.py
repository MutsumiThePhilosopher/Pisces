"""Reference-bound reads, accepted writes and an in-model generation boundary.

The physical state belongs to the original N01 owner. This projection adds
a persistent semantic posterior. Only a verified occurrence can advance it.
Direct Qwen activations from an uncommitted answer are merely a proposal.
"""
from contextlib import contextmanager
from dataclasses import dataclass,replace

import torch

from . import episode_code,state_link
from .conjecture import digest
from .neural_view import signature


@dataclass(frozen=True)
class Read:
    uid: str
    version: str
    scene: str
    physical: str
    numeric: torch.Tensor
    forecast: torch.Tensor
    ancestry: str
    seal: str

    def check(self):
        if self.seal!=digest([self.uid,self.version,self.scene,self.physical,
                              signature(self.numeric),signature(self.forecast),self.ancestry]):
            raise ValueError("stale numeric view")
        return self


@dataclass(frozen=True)
class Candidate:
    prompt: str
    answer: str
    revision: str
    basis: str
    content: torch.Tensor
    seal: str

    @classmethod
    def freeze(cls,prompt,answer,revision,basis,content):
        frozen = content.detach().contiguous().cpu().clone()
        return cls(prompt,answer,revision,basis,frozen,
                   digest([prompt,answer,revision,basis,signature(frozen)]))

    def check(self,prompt,answer,revision,basis):
        if (self.prompt!=prompt or self.answer!=answer or self.basis!=basis or self.revision!=revision or
                self.seal!=digest([prompt,answer,revision,basis,signature(self.content)])):
            raise ValueError("a different statement, model or memory")
        return self.content


@dataclass(frozen=True)
class TheoryWrite:
    """An accepted, version-specific *interpretation*, not a physical source."""
    node: str
    authority: str
    encoding: str
    semantic: torch.Tensor
    seal: str

    @classmethod
    def accept(cls,node,report,candidate,view):
        if digest(report)!=node.provenance or report["answer"]["truncated"]:
            raise ValueError("different or incomplete theory proposal")
        term = report["input"]
        code = candidate.check(term["context"],digest(report["answer"]["answer"]),
                               term["revision"],view.check().seal)
        parts = [node.seal,node.provenance,candidate.seal,signature(code)]
        return cls(*parts[:3],code.clone(),digest(parts))

    @classmethod
    @torch.no_grad()
    def encode(cls,node,processor,model,revision):
        """Earlier approved text with no retained activations can be re-encoded."""
        from .theory_graph import VERSION
        task = episode_code.passage(processor.tokenizer,VERSION,node.body)
        result, = episode_code.extract(model.model.language_model,[task],
                                       processor.tokenizer.pad_token_id)
        code = result[0][None]
        parts = [node.seal,node.provenance,digest([revision,task.seal]),signature(code)]
        return cls(*parts[:3],code,digest(parts))

    def check(self,node):
        if (self.node!=node.seal or self.authority!=node.provenance or
                digest([self.node,self.authority,self.encoding,signature(self.semantic)])!=self.seal):
            raise ValueError("different theory or changed activation")
        return self.semantic


class Stream:
    """A persistent augmentation, replayable from chronological inputs."""
    def __init__(self,model,version):
        self.model = model.eval().requires_grad_(False)
        self.version = version
        self.keys = []
        self.positions = {}
        self.rows = []
        self.seals = []
        self.head = "0"*64
        self.last = 0

    @torch.no_grad()
    def commit(self,entry,sensory,semantic):
        # Outcome pointers belong to the scoring projection, never to a key,
        # including its provenance digest, that can be used before delivery.
        entry = replace(entry,later=0,verified=0)
        if entry.seq<=self.last or entry.uid in self.positions:
            raise ValueError("a new chronological occurrence is required")
        if len(sensory)!=1 or len(semantic)!=1:
            raise ValueError("one bound episode at a time")
        current = self.rows[-1].recurrent[None] if self.rows else None
        state = self.model.integrate(sensory.detach().clone(),semantic,current)
        if any(not v.isfinite().all() for v in state):
            raise ValueError("nonfinite update")
        h = digest([self.head,self.version,entry.seal,signature(sensory),signature(semantic)])
        self.positions[entry.uid] = len(self.keys)
        self.keys.append(entry)
        self.rows.append(state)
        self.seals.append(h)
        self.head,self.last = h,entry.seq
        return h

    @classmethod
    @torch.no_grad()
    def replay(cls,model,version,data,stop=None):
        obj = cls(model,version)
        stop = len(data) if stop is None else stop
        if not 0<=stop<=len(data):
            raise ValueError("invalid read prefix")
        # Match the one-occurrence runtime reduction order even at a short
        # final chunk. A longer future must not change an earlier digest.
        for i in range(stop):
            sensory = model.observe(**{k:v[i:i+1] for k,v in data.world.items()})
            obj.commit(data.bindings[i],sensory,data.content[i:i+1])
        return obj

    @torch.no_grad()
    def read(self,uid,*,before=False):
        """Retain the physical basis while comparing the actual prior memory."""
        i = self.positions[uid]
        key = self.keys[i]
        sensed = self.rows[i].sensory
        source = i-int(before)
        recent = self.model.c.recent
        cells = [self.rows[j].memory if j>=0 else torch.zeros_like(self.rows[i].memory)
                 for j in range(source,source-recent,-1)]
        prior = (self.rows[source].recurrent if source>=0 else torch.zeros_like(self.rows[i].recurrent))
        bank = torch.cat((sensed,prior[:,None],*cells),1)
        prediction = self.model.effects(torch.cat((prior,sensed.mean(1)),-1))
        ancestry = self.seals[source] if source>=0 else "0"*64
        seal = digest([uid,self.version,key.scene,key.state,signature(bank),signature(prediction),ancestry])
        return Read(uid,self.version,key.scene,key.state,bank,prediction,ancestry,seal)

    @torch.no_grad()
    def theory(self,uid,graph,bindings):
        """Derive a current posterior, retracting descendants by replay.

        No write to a sensory field or to the authoritative history. This
        read exists after the graph, never as a feature of its own past.
        """
        view = self.read(uid)
        pos = self.positions[uid]
        current = self.rows[pos]
        sensory = current.sensory
        memory = view.numeric[:,sensory.size(1)+1:]
        parent = view.ancestry
        for key,node in graph.entries.items():
            if key not in bindings or not graph.active(key):
                continue
            binding = bindings[key]
            semantic = binding.check(node)
            if semantic.shape[:2]!=current.memory.shape[:2]:
                raise ValueError("stale or incompatible theory encoding")
            current = self.model.integrate(sensory,semantic,current.recurrent[None])
            memory = torch.cat((memory,current.memory),1)
            parent = digest([parent,binding.seal])
        if parent==view.ancestry:
            return view
        bank = torch.cat((sensory,current.recurrent[:,None],memory),1)
        seal = digest([uid,self.version,view.scene,view.physical,signature(bank),
                       signature(current.forecast),parent])
        return Read(uid,self.version,view.scene,view.physical,bank,current.forecast,parent,seal)


class Generation:
    """Couple a single frozen Qwen job, without persisting KV or raw tokens."""
    def __init__(self,model,link,view):
        self.model,self.link,self.view = model,link,view
        self.steps = 0
        self.produced = []
        self.prefill = 0
        self.completed = False

    @contextmanager
    def session(self):
        if self.steps or self.completed:
            raise ValueError("reuse the state, not a generation session")
        language = self.model.model.language_model
        bank = self.view.check().numeric.to(self.model.device)
        def observe(_,inputs,out):
            self.steps += 1
            if self.steps==1:
                self.prefill = out.size(1)
            else:
                self.produced.append(out[0].detach().clone())
        h = language.norm.register_forward_hook(observe)
        try:
            with state_link.coupled(language,self.link,bank):
                yield
            self.completed = True
        finally:
            h.remove()

    def finish(self,reply,revision):
        if not self.completed or reply["truncated"] or not self.produced:
            raise ValueError("only complete decoded content is a write proposal")
        if reply["tokens"]!=[self.prefill,self.steps]:
            raise ValueError("not a single cached generation")
        tokens = torch.cat(self.produced,0)
        if tokens.size(0)!=self.steps-1 or not tokens.isfinite().all():
            raise ValueError("incomplete hidden trajectory")
        code = episode_code.pool(tokens,0,tokens.size(0))[None]
        return Candidate.freeze(reply["context"],digest(reply["answer"]),revision,
                                self.view.seal,code)
