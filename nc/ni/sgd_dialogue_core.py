"""Numeric-only readout of a bounded dialogue continuation model."""
import numpy as np

DIMS = 512
STAGES = 4
LABELS = 6
ARMS = ("global","stage","lexical","delta")
SHAPES = {"stage_count":(STAGES,),"stage_label":(STAGES,LABELS),"word_count":(DIMS,),
          "word_label":(DIMS,LABELS),"delta":(DIMS,LABELS)}
STATE_BYTES = sum(int(np.prod(shape))*4 for shape in SHAPES.values())


def sigmoid(value):
    return 1/(1+np.exp(-np.clip(value,-30,30)))


def stage_probabilities(state,mass):
    label = state["stage_label"].astype(np.float64)
    size = state["stage_count"].astype(np.float64)
    prior = (1+label.sum(axis=0))/(2+size.sum())
    return prior,(label+mass*prior)/(size[:,None]+mass)


class Dialogue:
    def __init__(self,spec):
        self.batch = int(spec["batch"])
        self.mass = float(spec["shrink_mass"])
        self.fraction = float(spec["lexical_weight"])

    def initialize(self,seed=0):
        return {name:np.zeros(shape,dtype=np.float32) for name,shape in SHAPES.items()}

    def advance(self,state,elapsed,ticks):
        return state

    def checkpoint(self,state):
        return {name:value.copy() for name,value in state.items()}

    def restore(self,arrays):
        if set(arrays)!=set(SHAPES):
            raise ValueError("unexpected dialogue checkpoint fields")
        for name,value in arrays.items():
            if value.shape!=SHAPES[name] or value.dtype!=np.float32 or not np.isfinite(value).all():
                raise ValueError("invalid dialogue checkpoint tensor")
            if name!="delta" and np.any(value<0):
                raise ValueError("negative sufficient statistic")
        if np.any(arrays["stage_label"]>arrays["stage_count"][:,None]):
            raise ValueError("invalid stage outcome count")
        if np.any(arrays["word_label"]>arrays["word_count"][:,None]+1e-3):
            raise ValueError("invalid lexical outcome count")
        return self.checkpoint(arrays)

    def readout(self,state,query):
        if query.shape!=(self.batch*DIMS,):
            raise ValueError("invalid dialogue query geometry")
        if not np.any(query):
            return np.zeros(len(ARMS)*self.batch*LABELS,dtype=np.float32)
        cues = query.reshape(self.batch,DIMS)
        stage = cues[:,:STAGES]
        if np.any((stage!=0)&(stage!=1)) or not np.all(stage.sum(axis=1)==1) or np.any(cues<0):
            raise ValueError("invalid stage or word features")
        global_p,stage_p = stage_probabilities(state,self.mass)
        baseline = stage_p[stage.argmax(axis=1)]
        lexical = cues[:,STAGES:]
        count = state["word_count"][STAGES:,None].astype(np.float64)
        scores = (state["word_label"][STAGES:]+self.mass*global_p)/(count+self.mass)
        denominator = lexical.sum(axis=1,dtype=np.float64)[:,None]
        local = np.divide(lexical@scores,denominator,
                          out=np.broadcast_to(global_p,baseline.shape).copy(),where=denominator>0)
        lexical_p = self.fraction*local+(1-self.fraction)*baseline
        logit = np.log(baseline/(1-baseline))
        adapted = sigmoid(logit+cues@state["delta"])
        return np.asarray((np.broadcast_to(global_p,baseline.shape),baseline,lexical_p,adapted),dtype=np.float32).ravel()


def load_core(path):
    with np.load(path,allow_pickle=False) as spec:
        return Dialogue(spec)
