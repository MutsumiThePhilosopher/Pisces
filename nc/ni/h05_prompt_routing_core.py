"""Two numerical banks routed from current wording within the original state budget."""
import numpy as np

from h05_observed_pair_core import ACTIVE_CAP,EVENT_WIDTH,FEATURES,HIDDEN,SLOTS,STATE_BYTES,WIDTH
from h05_open_learning_core import LearningCore,load_core as frozen

KEY=32
BANK=64
RULE="prototype"
RULES=("prototype","hash","oracle")


def select(name):
    global RULE
    if name not in RULES:
        raise ValueError("unsupported bank routing")
    RULE=name


def split(state):
    """Convert the dense starting record without training the routing keys."""
    return dict(fast=state["fast"].reshape(2,BANK).copy(),
                trace=state["trace"].reshape(2,KEY,2).mean(axis=2).astype(np.float32),
                keys=np.zeros((2,KEY),np.float32))


class PromptRoutingCore(LearningCore):
    def __init__(self,projection,bias,rule):
        super().__init__(projection,bias)
        self.rule=rule

    def initialize(self,seed=0):
        return split(super().initialize(seed))

    def restore(self,state):
        shapes={"fast":(2,BANK),"trace":(2,KEY),"keys":(2,KEY)}
        if set(state)!=set(shapes) or any(a.shape!=shapes[n] or a.dtype!=np.float32 or not np.isfinite(a).all()
                                         for n,a in state.items()):
            raise ValueError("incompatible routing-state layout")
        if (np.max(np.abs(state["fast"]))>2 or np.any(state["trace"]<0) or np.max(state["trace"])>8
                or np.max(np.linalg.norm(state["keys"],axis=1))>1.00001):
            raise ValueError("invalid bounded routing-state range")
        return self.checkpoint(state)

    def route(self,state,header,writing=False):
        key=header[:KEY]
        if (header[KEY] not in (0,1,2) or np.any(header[KEY+1:])
                or (self.rule!="oracle" and header[KEY]) or np.linalg.norm(key)>1.00001):
            raise ValueError("invalid numerical prompt header")
        if self.rule=="oracle":
            return max(0,int(header[KEY])-1)
        if self.rule=="hash":
            return int(float(key@np.linspace(-1.,1.,KEY,dtype=np.float32))>0.)
        known=np.linalg.norm(state["keys"],axis=1)>0
        sims=state["keys"]@key
        scores=np.where(known,sims,-2.)
        nearest=int(np.argmax(scores))
        empty=np.flatnonzero(~known)
        if writing and len(empty) and scores[nearest]<.72:
            return int(empty[0])
        return nearest

    def readout(self,work):
        options=work["current"].reshape(SLOTS,FEATURES+2)
        state=work["persistent"]
        slot=self.route(state,options[-1])
        lower=slot*BANK
        h=self.encode(options[:,:FEATURES])[:,lower:lower+BANK]
        values=h@state["fast"][slot]+options[:,-2]
        return np.where(options[:,-1],values,-32).astype(np.float32)

    def feedback(self,state,feature):
        if feature.shape!=(EVENT_WIDTH,) or feature.dtype!=np.float32 or not np.isfinite(feature).all():
            raise ValueError("invalid routed feedback slate")
        frame=feature.reshape(SLOTS,FEATURES+2)
        rows=frame[:-1]
        status=rows[:,-1]
        if not np.isin(status,(0,1,2)).all() or np.any(rows[status==0]):
            raise ValueError("invalid feedback rows")
        if not np.any(status):
            return self.checkpoint(state)
        slot=self.route(state,frame[-1],writing=True)
        new=self.checkpoint(state)
        if self.rule=="prototype" and not np.any(new["keys"][slot]):
            new["keys"][slot]=frame[-1,:KEY]
        low=slot*BANK
        w=new["fast"][slot]
        trace=new["trace"][slot]
        p=rows[status==2,:FEATURES]
        n=rows[status==1,:FEATURES]
        if not len(p) or not len(n):
            w*=.996
            trace*=.97
            return new
        pos=self.encode(p)[:,low:low+BANK]
        neg=self.encode(n)[:,low:low+BANK]
        delta=pos[np.argmax(pos@w)]-neg[np.argmax(neg@w)]
        squared=np.dot(delta,delta)
        margin=np.dot(delta,w)
        if margin<0 and squared>1.e-12:
            w[:]=np.clip(w-(margin/squared)*delta,-2.,2.)
        direction=delta/max(np.float32(.04),np.linalg.norm(delta))
        trace[:]=.97*trace+(direction**2).reshape(KEY,2).mean(axis=1)
        loss=1/(1+np.exp(np.clip(np.dot(direction,w),-12,12)))
        w[:]=(.996*w+.43*loss*direction/np.sqrt(.08+np.repeat(trace,2))).clip(-2.,2.)
        return new


def load_core(path):
    core=frozen(path)
    return PromptRoutingCore(core.projection,core.bias,RULE)
