"""One bounded contrastive update from a slate of verified action outcomes."""
import numpy as np

import h05_open_learning_core as base
from h05_open_learning_core import ACTIVE_CAP,HIDDEN,SLOTS,STATE_BYTES,WIDTH

EVENT_WIDTH = WIDTH
ALGORITHM = "relative"


def select_algorithm(name):
    global ALGORITHM
    if name not in ("relative","pointwise"):
        raise ValueError("unsupported frozen update rule")
    ALGORITHM=name


class ComparativeCore(base.LearningCore):
    def __init__(self,projection,bias,algorithm):
        super().__init__(projection,bias)
        self.algorithm=algorithm

    def feedback(self,state,feature):
        if feature.shape!=(EVENT_WIDTH,) or feature.dtype!=np.float32 or not np.isfinite(feature).all():
            raise ValueError("wrong numeric slate")
        rows=feature.reshape(SLOTS,base.FEATURES+2)
        status=rows[:,-1]
        if not np.isin(status,(0,1,2)).all() or np.any(rows[status==0]):
            raise ValueError("invalid observed-action outcomes")
        if self.algorithm=="pointwise":
            # Input rows preserve actual attempt order; no repeated calls are made.
            for row in rows[status!=0]:
                event=row.copy()
                event[-1]-=1
                state=super().feedback(state,event)
            return state
        positive=rows[status==2,:base.FEATURES]
        negative=rows[status==1,:base.FEATURES]
        if not len(positive) or not len(negative):
            return dict(fast=(.996*state["fast"]).astype(np.float32),
                        trace=(.97*state["trace"]).astype(np.float32))
        difference=self.encode(positive).mean(axis=0)-self.encode(negative).mean(axis=0)
        direction=difference/max(np.float32(.04),np.linalg.norm(difference))
        trace=.97*state["trace"]+direction**2
        margin=np.clip(np.dot(direction,state["fast"]),-12,12)
        residual=1/(1+np.exp(margin))
        update=(.996*state["fast"] + .43*residual*direction/np.sqrt(.08+trace)).clip(-2,2)
        return dict(fast=update.astype(np.float32),trace=trace.astype(np.float32))


def load_core(path):
    frozen=base.load_core(path)
    return ComparativeCore(frozen.projection,frozen.bias,ALGORITHM)
