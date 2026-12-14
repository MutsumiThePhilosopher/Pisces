"""Finite one-step information acquisition. No simulator internals in planning.

Dimensions are [case, hypothesis, possible visible response]. The joint and
conditional expected losses are estimates fixed before the trial. Future actions
are functions of a visible response only. No parameter-uncertainty bonus.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Plan:
    direct: np.ndarray
    conditional: np.ndarray
    prior: np.ndarray
    probability: np.ndarray
    posterior: np.ndarray
    gain: np.ndarray
    direct_loss: np.ndarray
    after_loss: np.ndarray

    def choose(self,cost,epistemic=1.):
        if not np.isfinite(cost) or not np.isfinite(epistemic) or min(cost,epistemic)<0:
            raise ValueError("invalid planning cost")
        # Only information about the same initially unknown state is valued.
        return self.after_loss+cost-epistemic*self.gain < self.direct_loss


def plan(joint,before,after):
    """before [B,H,A], after [B,H,Y,A']. -log preference up to a shared constant."""
    j,base,follow = (np.asarray(x,dtype=np.float64) for x in (joint,before,after))
    if (j.ndim!=3 or base.ndim!=3 or follow.ndim!=4 or base.shape[:2]!=j.shape[:2]
            or follow.shape[:3]!=j.shape or not all(np.isfinite(x).all() for x in (j,base,follow))
            or (j<0).any() or not np.allclose(j.sum((1,2)),1,rtol=1e-8,atol=1e-10)):
        raise ValueError("invalid joint or costs")
    prior = j.sum(2)
    py = j.sum(1)
    post = np.divide(j,py[:,None,:],out=np.zeros_like(j),where=py[:,None,:]>0)
    # Sum joint-weighted KL, giving impossible observations zero weight.
    ratio = np.divide(post,prior[:,:,None],out=np.ones_like(j),where=j>0)
    gain = np.maximum(0.,(j*np.log(ratio)).sum((1,2)))
    now = (prior[:,:,None]*base).sum(1)
    given = (post[:,:,:,None]*follow).sum(1)
    return Plan(now.argmin(1),given.argmin(2),prior,py,post,gain,now.min(1),
                (py*given.min(2)).sum(1))


def empirical(x,known,labels,outcomes,loss_if_inspect,immediate,nstates,nout,k=64):
    """Local empirical likelihood from completed reference episodes.

    An actual outcome is never needed for a queried row. Possible reactions that
    have no reference support inherit the direct action and confer no benefit.
    """
    x,known = np.asarray(x,dtype=float),np.asarray(known,dtype=float)
    h,y = np.asarray(labels),np.asarray(outcomes)
    n = len(known)
    if not (len(h)==len(y)==len(loss_if_inspect)==n and 0<k<=n and np.all((h>=0)&(h<nstates))
            and np.all((y>=0)&(y<nout))):
        raise ValueError("bad reference labels")
    scales = np.maximum(known.std(0),1e-5)
    distances = (((x[:,None,:]-known[None,:,:])/scales)**2).sum(-1)
    neighbors = np.argsort(distances,axis=1,kind="stable")[:,:k]
    group = np.arange(len(x))[:,None],h[neighbors],y[neighbors]
    counts = np.zeros((len(x),nstates,nout),dtype=float)
    extra = np.zeros((*counts.shape,loss_if_inspect.shape[-1]),dtype=float)
    np.add.at(counts,group,1.)
    np.add.at(extra,group,loss_if_inspect[neighbors])
    expected = extra/np.maximum(counts[...,None],1)
    decision = plan(counts/k,np.broadcast_to(immediate,(len(x),*immediate.shape)),expected)
    return decision
