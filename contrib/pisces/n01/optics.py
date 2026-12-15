"""A sensor, independent of applications, language, actions, or model weights.

Square patches on a grid. Compare each patch with *all* possible positions
in the next picture, in both dimensions. Correlation is evidence of apparent
motion, not proof of object identity. Missing measurements have zero weight.
"""
from functools import lru_cache

import torch
from torch.nn import functional as F


def raster(rgb,side):
    if (rgb.dtype!=torch.uint8 or rgb.ndim!=4 or rgb.shape[3]!=3 or
            side<4 or min(rgb.shape[1:3])<side or any(n%side for n in rgb.shape[1:3])):
        raise ValueError("aligned uint8 RGB required")
    return rgb.permute(0,3,1,2).contiguous().float()/255


def lattice(height,width,like):
    coords = [(torch.arange(n,device=like.device,dtype=torch.float32)+.5)/n
              for n in (height,width)]
    y,x = torch.meshgrid(*coords,indexing="ij")
    return torch.stack([x,y],dim=-1).flatten(0,1)


def expose(rgb,side=10):
    """Returns only measurements from the present frame, in row-major order."""
    x = raster(rgb,side)
    b,_,h,w = x.shape
    patches = F.unfold(x,side,stride=side).transpose(1,2).reshape(-1,3,side,side)
    mean = patches.mean((2,3))
    contrast = patches.std((2,3),correction=0)
    light = patches.mean(1,keepdim=True)
    detail = F.adaptive_avg_pool2d(light,4)-light.mean((2,3),keepdim=True)
    horizontal = (light[:,:,:,1:]-light[:,:,:,:-1]).abs().mean((2,3))
    vertical = (light[:,:,1:,:]-light[:,:,:-1,:]).abs().mean((2,3))
    desc = torch.cat([2*mean-1,4*contrast,4*detail.flatten(1),4*horizontal,4*vertical],dim=1)
    places = lattice(h//side,w//side,x).unsqueeze(0).expand(b,-1,-1)
    return torch.cat([places,desc.reshape(b,-1,24)],dim=-1)


def correlations(x,side,step):
    values = F.unfold(x,side,stride=step)
    values -= values.mean(1,keepdim=True)
    strength = values.square().mean(1).sqrt()
    return F.normalize(values,dim=1,eps=.01),strength


@lru_cache(maxsize=2)
def geometry(h,w,side,device):
    like = torch.empty(0,device=device)
    u = lattice(h//side,w//side,like)
    v = lattice(h-side+1,w-side+1,like)
    scale = v.new_tensor([w,h])
    v = (v*(scale-side+1)+(side-1)/2)/scale
    delta = v[None]-u[:,None]
    return u,v,.10*delta.abs().sum(-1)


def displacements(before,after,side,active=None):
    """Match source coordinates to any destination. Very weak texture is ambiguous."""
    _,_,h,w = before.shape
    count = h*w//(side*side)
    subset = None
    if active is not None and before.shape[0]==1 and before.device.type=="cpu":
        indices = active[0,:,0].nonzero().flatten()
        n = len(indices)
        if not n:
            return before.new_zeros((1,count,2)),before.new_zeros((1,count))
        if n*2<count:
            # A 1-row GEMV can lose the rounding of the original GEMM.
            # Pad this calculation, never the observation or destination.
            subset = F.pad(indices,(0,(-n)%16))
    source,contrast = correlations(before.mean(1,keepdim=True),side,side)
    dest,_ = correlations(after.mean(1,keepdim=True),side,1)
    u,v,penalty = geometry(h,w,side,before.device)
    if subset is not None:
        source,contrast = source[:,:,subset],contrast[:,subset]
        u,penalty = u[subset],penalty[subset]
    # A small symmetric preference for shorter matches disambiguates repeated pixels.
    score = source.transpose(1,2)@dest
    score -= penalty
    confidence,index = score.max(2)
    flow = v[index]-u
    quality = ((confidence-.33)/.55).clamp(0,1)*((contrast-.012)/.034).clamp(0,1)
    if subset is not None:
        whole = before.new_zeros((1,count,2))
        weights = before.new_zeros((1,count))
        whole[:,indices] = flow[:,:n]
        weights[:,indices] = quality[:,:n]
        return whole,weights
    return flow,quality


def compare(first,second,side=10,*,weighted_only=False):
    """Action-blind transition evidence and per-dimension observability.

    Coordinates are fractions of the field, rescaled equally for x and y.
    The final three channels preserve innovations even without correspondence.
    """
    if first.shape!=second.shape:
        raise ValueError("field boundaries changed without a new reference")
    a,b = raster(first,side),raster(second,side)
    def cells(v):
        return F.avg_pool2d(v,side,stride=side).flatten(2).transpose(1,2)
    variation = cells((b-a).abs()).mean(-1,keepdim=True)
    change = (variation*30).clamp(0,1)
    # In passive scoring, displacement is multiplied by the change mask.
    # Skip that search only when the *entire* patch is exactly unchanged.
    # Keep the original dense API for all callers that use the raw field.
    displacement,quality = displacements(a,b,side,change if weighted_only else None)
    drift = cells(b-a).clamp(-.5,.5)
    confidence = quality.unsqueeze(-1)*change
    response = torch.cat([change,4*displacement,2*drift],dim=2)
    ones = torch.ones_like(change)
    weights = torch.cat([ones,confidence.expand_as(displacement),ones.expand_as(drift)],dim=2)
    return response,weights
