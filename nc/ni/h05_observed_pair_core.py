"""Use only the highest-scored real positive and real negative in a numeric slate."""
import numpy as np

from h05_sparse_revision_core import ACTIVE_CAP,EVENT_WIDTH,FEATURES,HIDDEN,SLOTS,STATE_BYTES,WIDTH,SparseRevisionCore
from h05_open_learning_core import load_core as inherited

MODE="mean-carry"
AVAILABLE=("mean-carry","mean-project","top-carry","top-project")


def select(mode):
    if mode not in AVAILABLE:
        raise ValueError("unrecognized feedback rule")
    global MODE
    MODE=mode


class ObservedPairCore(SparseRevisionCore):
    def __init__(self,projection,bias,mode):
        super().__init__(projection,bias,mode.split("-")[1])
        self.selection=mode.split("-")[0]

    def feedback(self,state,feature):
        if self.selection=="mean":
            return super().feedback(state,feature)
        if feature.shape!=(EVENT_WIDTH,) or feature.dtype!=np.float32 or not np.isfinite(feature).all():
            raise ValueError("invalid observed feedback slate")
        rows=feature.reshape(SLOTS,FEATURES+2)
        status=rows[:,-1]
        if not np.isin(status,(0,1,2)).all() or np.any(rows[status==0]):
            raise ValueError("invalid outcome marks")
        positives=np.flatnonzero(status==2)
        negatives=np.flatnonzero(status==1)
        if not len(positives) or not len(negatives):
            return super().feedback(state,feature)
        positive_scores=self.encode(rows[positives,:FEATURES])@state["fast"]
        negative_scores=self.encode(rows[negatives,:FEATURES])@state["fast"]
        p=int(positives[np.argmax(positive_scores)])
        n=int(negatives[np.argmax(negative_scores)])
        pair=np.zeros_like(rows)
        pair[0],pair[1]=rows[p],rows[n]
        return super().feedback(state,pair.ravel())


def load_core(path):
    core=inherited(path)
    return ObservedPairCore(core.projection,core.bias,MODE)
