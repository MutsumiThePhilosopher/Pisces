"""Bounded learned inspection head within the prior 1024-byte numeric worker."""
import numpy as np

from h05_contrastive_routing_core import ContrastivePairedCore, load_core as inherited
from h05_open_learning_core import ACTIVE_CAP, FEATURES, SLOTS, WIDTH
from h05_paired_core import EVENT_WIDTH, STATE_BYTES


CLEAR = -3
LEARN = -4
READ = -5
EXTRA_WORK_BYTES = 3584
THRESHOLD = -.10  # Reserve a narrow read margin around the two-call recovery break-even point.


def assess(theta, curve, sample, expected):
    pred = 1 / (1 + np.exp(-np.clip(sample @ theta,-12,12)))
    error = expected - pred
    next_curve = .97*curve + sample**2
    next_theta = np.clip(.997*theta + .31*error*sample/np.sqrt(.06+next_curve),-4,4)
    return next_theta.astype(np.float32),next_curve.clip(0,8).astype(np.float32)


class SelectiveGate(ContrastivePairedCore):
    def feature(self,value):
        # Use the existing frozen projection. The intercept occupies a registered lane.
        embedded = self.encode(value)[:32].copy() * np.float32(3)
        embedded[0]=1
        return embedded

    def readout(self,work):
        packet=work["current"].reshape(SLOTS, FEATURES+2)
        if packet[-1,-2] != READ:
            return super().readout(work)
        if np.any(packet[1:-1]) or np.any(packet[-1,:-2]) or packet[-1,-1] or packet[0,-1]!=1 or packet[0,-2]:
            raise ValueError("Invalid selective gate query")
        coef=work["persistent"]["trace"][0]-4
        out=np.full(SLOTS,-32,np.float32)
        out[0]=self.feature(packet[0,:FEATURES])@coef
        return out

    def feedback(self,state,feedback):
        if feedback.shape!=(EVENT_WIDTH,) or feedback.dtype!=np.float32 or not np.isfinite(feedback).all():
            raise ValueError("Invalid selective numeric feedback")
        frame=feedback.reshape(SLOTS,FEATURES+2)
        op=frame[-1,-1]
        if op not in (CLEAR,LEARN):
            return super().feedback(state,feedback)
        if np.any(frame[1:-1]) or np.any(frame[-1,:-1]) or frame[0,-2] or frame[0,-1] not in (0,1):
            raise ValueError("Unexpected inspection learning frame")
        new=self.checkpoint(state)
        if op==CLEAR:
            if np.any(frame[0]):
                raise ValueError("Gate initialization cannot carry observations")
            new["trace"][0].fill(4)
            new["trace"][1].fill(0)
        else:
            beta,variance=assess(state["trace"][0]-4,state["trace"][1],self.feature(frame[0,:FEATURES]),frame[0,-1])
            new["trace"][0]=beta+4
            new["trace"][1]=variance
        # The action fast weights and keys remain unchanged while learning when to observe.
        return new


def load_core(path):
    base=inherited(path)
    return SelectiveGate(base.projection,base.bias,"prototype")
