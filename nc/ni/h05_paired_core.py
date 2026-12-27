"""Small co-observation update for the inherited 1024-byte router."""
import numpy as np

from h05_prompt_routing_core import ACTIVE_CAP,EVENT_WIDTH,FEATURES,HIDDEN,KEY,SLOTS,STATE_BYTES,WIDTH
from h05_prompt_routing_core import PromptRoutingCore
from h05_open_learning_core import load_core as frozen

PAIR_ROW=0
PAIR_FLAG=-1
BLEND=np.float32(.5)


class PairedCore(PromptRoutingCore):
    def feedback(self,state,feature):
        if feature.shape!=(EVENT_WIDTH,) or feature.dtype!=np.float32 or not np.isfinite(feature).all():
            raise ValueError("invalid fixed-width feedback frame")
        frame=feature.reshape(SLOTS,FEATURES+2)
        if frame[PAIR_ROW,-1]!=PAIR_FLAG:
            return super().feedback(state,feature)
        raw,head=frame[PAIR_ROW,:KEY],frame[-1]
        if (np.any(frame[PAIR_ROW,KEY:-1]) or np.any(frame[1:-1])
            or np.linalg.norm(raw)>1.00001 or not np.any(raw) or not np.any(head[:KEY])):
            raise ValueError("invalid paired numerical observation")
        j=self.route(state,head)
        new=self.checkpoint(state)
        candidate=(1-BLEND)*new["keys"][j]+BLEND*raw
        norm=np.linalg.norm(candidate)
        if norm>1.e-7:
            new["keys"][j]=(candidate/norm).astype(np.float32)
        return new


def load_core(path):
    model=frozen(path)
    return PairedCore(model.projection,model.bias,"prototype")
