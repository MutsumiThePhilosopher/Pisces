"""Update clean observed outcomes while preserving the frozen mixed-slate rule."""
import numpy as np

from h05_observed_pair_core import ACTIVE_CAP, EVENT_WIDTH, FEATURES, HIDDEN, SLOTS, STATE_BYTES, WIDTH, ObservedPairCore
from h05_open_learning_core import LearningCore, load_core as inherited

RULES = ("pair", "positive", "signed")
MODE = "pair"


def select(mode):
    if mode not in RULES:
        raise ValueError("unknown single-class treatment")
    global MODE
    MODE = mode


class SingleClassCore(ObservedPairCore):
    def __init__(self, projection, bias, treatment):
        super().__init__(projection, bias, "top-project")
        self.treatment = treatment

    def feedback(self, state, feature):
        if self.treatment == "pair":
            return super().feedback(state,feature)
        if feature.shape != (EVENT_WIDTH,) or feature.dtype != np.float32 or not np.isfinite(feature).all():
            raise ValueError("invalid observed feedback slate")
        rows=feature.reshape(SLOTS,FEATURES+2)
        status=rows[:,-1]
        if not np.isin(status,(0,1,2)).all() or np.any(rows[status==0]):
            raise ValueError("invalid outcome marks")
        observed=rows[status!=0]
        classes=set(observed[:,-1])
        if len(classes)!=1 or (self.treatment=="positive" and 2 not in classes):
            return super().feedback(state,feature)
        for row in observed:
            event=row.copy()
            event[-1]-=1
            state=LearningCore.feedback(self,state,event)
        return state


def load_core(path):
    raw=inherited(path)
    return SingleClassCore(raw.projection,raw.bias,MODE)
