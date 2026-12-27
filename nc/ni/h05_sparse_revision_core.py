"""Directional correction of contradicted fast weights with bounded state."""
import numpy as np

import h05_relative_feedback_core as previous
from h05_relative_feedback_core import ACTIVE_CAP,EVENT_WIDTH,HIDDEN,SLOTS,STATE_BYTES,WIDTH
from h05_open_learning_core import FEATURES

RULE="project"


def select_rule(name):
    global RULE
    if name not in ("project","trigger-reset","carry"):
        raise ValueError("unsupported correction rule")
    RULE=name


class SparseRevisionCore(previous.ComparativeCore):
    def __init__(self,projection,bias,mode):
        super().__init__(projection,bias,"relative")
        self.mode=mode

    def feedback(self,state,feature):
        if feature.shape!=(EVENT_WIDTH,) or feature.dtype!=np.float32 or not np.isfinite(feature).all():
            raise ValueError("invalid outcome slate")
        if self.mode!="carry":
            rows=feature.reshape(SLOTS,FEATURES+2)
            status=rows[:,-1]
            hit=rows[status==2,:FEATURES]
            miss=rows[status==1,:FEATURES]
            if len(hit) and len(miss):
                delta=self.encode(hit).mean(axis=0)-self.encode(miss).mean(axis=0)
                squared=np.dot(delta,delta)
                projection=np.dot(delta,state["fast"])
                if projection<0 and squared>1.e-12:
                    if self.mode=="project":
                        fast=(state["fast"]-(projection/squared)*delta).clip(-2,2).astype(np.float32)
                        state=dict(fast=fast,trace=state["trace"])
                    else:
                        state=self.initialize()
        return super().feedback(state,feature)


def load_core(path):
    frozen=previous.load_core(path)
    return SparseRevisionCore(frozen.projection,frozen.bias,RULE)
