"""Pre-commit predictions in the frozen backbone's observation space.

A scene is an available AV01 reading. A return is a new observation from
a confirmed request. There is no label for an unissued action, an inferred
object identity, or the success of a personal project.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import av_assets,av_features,av_state,experience_meaning as meaning,experience_state as es
from .conjecture import digest
from .trajectory import materialize


FORMAT = "semantic-outlook/4"
VISION_WIDTH = 384


@dataclass(frozen=True)
class Scene:
    uid: str
    seq: int
    captured: float
    payload: str
    code: torch.Tensor
    arrived: int
    stream: str


def observe(db,seq,uid,payload,x,arrived):
    if x.get("kind")!="vision" or x.get("view")!="scene":
        return None
    if x.get("encoder")!=av_assets.VISION or not x.get("features"):
        return None
    matrix = json.loads(materialize(db,x["features"]))
    z = torch.from_numpy(av_features.decode(matrix["vector"],VISION_WIDTH)).float()
    return Scene(uid,seq,float(x["captured"]),payload,z,arrived,x["capture_source"])


def fields(db,through):
    for seq,payload,arrived in db.execute("""SELECT seq,json_extract(body,'$.payload'),
            json_extract(body,'$.when') FROM audit
            WHERE kind='neural' AND seq<=? AND json_extract(body,'$.exhibit.source')=?
            AND json_extract(body,'$.exhibit.percept')='vision' ORDER BY seq""",(through,av_state.DERIVED)):
        op,r = json.loads(materialize(db,payload))
        if op!="intake" or r["speaker"]!=av_state.DERIVED:
            raise ValueError("inconsistent AV ancestry")
        frame = observe(db,seq,r["uid"],payload,json.loads(r["content"]),arrived)
        if frame is not None:
            yield frame


def describe(state):
    """The exact posterior available at the start of the original turn."""
    return torch.cat((state.latent,state.observed.mean(1),state.memory.mean(1)),-1)


def senses(scene,at):
    if scene is None:
        return torch.zeros(VISION_WIDTH+2)
    age = at/1.e6-scene.captured
    if age<0:
        raise ValueError("observation from the future")
    return torch.cat((scene.code,torch.tensor([1.,math.log1p(age)])))


def inputs(state,action,scene,at):
    return torch.cat((describe(state)[0],torch.as_tensor(action,dtype=torch.float32),senses(scene,at)))


def null_intervention(x,width):
    """The same sensory state, before issuing the proposed act."""
    key = x.clone()
    key[3*width:3*width+es.ACTION] = key.new_tensor(es.action())
    return key


@dataclass
class Memory:
    queries: torch.Tensor
    arrived: torch.Tensor
    values: torch.Tensor
    ids: list

    def appended(self,uid,key,instant,vector):
        if uid in self.ids:
            return self
        if self.ids and instant<self.arrived[-1]:
            raise ValueError("non-chronological receipt")
        return Memory(torch.cat((self.queries,key[None])),torch.cat((self.arrived,torch.tensor([instant]))),
                      torch.cat((self.values,vector[None])),[*self.ids,uid])

    def read(self,head,x,when):
        return head(x,when,self.queries,self.arrived,self.values)


class Outlook(nn.Module):
    """Learn how relevant each *already witnessed* return is to a proposed act.

    Train the same open-ended read used in normal inference. Durations are
    relative to delivery, never clock phases. No raw receipt from a later
    turn may enter the read. Earlier targets can be remembered even while
    parameters are frozen. This is separate from updating parameters.
    """
    def __init__(self,width):
        super().__init__()
        self.width = width
        self.groups = (width,width,width,es.ACTION,VISION_WIDTH,2)
        n = len(self.groups)+2
        self.metric = nn.Sequential(nn.Linear(n,width//2),nn.SiLU(),nn.Linear(width//2,1,bias=False))
        nn.init.zeros_(self.metric[-1].weight)
        self.register_buffer("spread",torch.ones(n))
        self.register_buffer("variance",torch.tensor(1.))

    def differences(self,x,when,queries,arrived):
        # Every component is a function only of the question and past
        # keys. For the high-dimensional AV feature use its full direction.
        def distance(p,q):
            return torch.cdist(p,q,compute_mode="donot_use_mm_for_euclid_dist")
        pieces = [distance(p,q) for p,q in zip(x.split(self.groups,1),
                   queries.split(self.groups,1),strict=True)]
        age = (when[:,None]-arrived[None,:]).double()/1.e6
        # A pre-existing view has no tool intervention. It may be the
        # very view just encoded for this query. Same time postconditions
        # are excluded, even if shaped like the request.
        observed = queries[:,3*self.width]==0
        return (torch.stack([*pieces,age.clamp_min(0).float(),
                observed.float()[None].expand_as(age)],-1),
                (age>0)|((age==0)&observed[None]))

    @torch.no_grad()
    def initialise(self,queries,values,when,memory):
        delta,allowed = self.differences(queries,when,memory.queries,memory.arrived)
        # Each channel's natural local resolution, from training data alone.
        near = delta.masked_fill(~allowed[:,:,None]|(delta==0),torch.inf).amin(1)
        for out,v in zip(self.spread,near.T):
            if v.isfinite().any():
                out.copy_(v[v.isfinite()].median().clamp_min(1.e-6))
        self.variance.copy_((values-values.mean(0)).square().sum(-1).mean().clamp_min(1.e-6))

    def forward(self,x,when,queries,arrived,values):
        d,allowed = self.differences(x,when,queries,arrived)
        if not allowed.any(1).all():
            raise ValueError("no measured history before this read")
        z = torch.log1p(d/self.spread)
        score = self.metric(z).squeeze(-1).masked_fill(~allowed,-torch.inf)
        attention = score.softmax(-1)
        return attention@values,attention


def source():
    return digest([sha256(Path(p).read_bytes()).hexdigest() for p in
                   (__file__,meaning.__file__,av_features.__file__)])


def embedding_id(y):
    return sha256(y.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
