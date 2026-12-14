"""An alternative update with a neutral fixed point for unresolved states."""
import torch
from torch import nn

from .reasoning import Iteration


class Neutral(Iteration):
    """Transport changes relative to a learned neutral state.

    In particular, applying any operator any number of times to that
    neutral state leaves it exactly unchanged. No extra path length,
    truth flag, solved bit or clock is supplied to the stopping network.
    """
    def __init__(self,hidden,relations=5):
        super().__init__(hidden,relations)
        del self.bias
        self.normalize = nn.LayerNorm(hidden,elementwise_affine=False)

    def core(self,inputs,work):
        b,s,h = work.shape
        parent = work.gather(1,inputs.predecessors[:,:,None].expand(-1,-1,h))
        bank = torch.einsum("bsh,rhd->bsrd",parent-self.pending,self.transform)
        shift = bank.gather(2,inputs.links[:,:,None,None].expand(-1,-1,1,h)).squeeze(2)
        return torch.where(inputs.observed[:,:,None],inputs.anchors,self.pending+self.normalize(shift))
