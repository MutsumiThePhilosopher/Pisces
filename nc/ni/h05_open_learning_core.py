"""Fixed numerical scorer with experience-dependent, bounded fast weights."""
import numpy as np

FEATURES = 64
HIDDEN = 128
SLOTS = 34
WIDTH = SLOTS * (FEATURES + 2)
EVENT_WIDTH = FEATURES + 2
STATE_BYTES = 2 * HIDDEN * 4
ACTIVE_CAP = 96 * 1024
MODEL_SEED = 682133


def frozen_arrays():
    rng = np.random.default_rng(MODEL_SEED)
    return dict(projection=(rng.standard_normal((FEATURES,HIDDEN)) * .52).astype(np.float32),
                bias=(rng.standard_normal(HIDDEN) * .21).astype(np.float32))


class LearningCore:
    def __init__(self, projection, bias):
        if (projection.shape != (FEATURES,HIDDEN) or bias.shape != (HIDDEN,)
                or projection.dtype != np.float32 or bias.dtype != np.float32
                or not np.isfinite(projection).all() or not np.isfinite(bias).all()):
            raise ValueError("invalid frozen network")
        self.projection = projection.copy()
        self.bias = bias.copy()
        self.projection.flags.writeable = self.bias.flags.writeable = False

    def initialize(self, seed=0):
        return dict(fast=np.zeros(HIDDEN,np.float32), trace=np.zeros(HIDDEN,np.float32))

    def checkpoint(self, state):
        return {k:v.copy() for k,v in state.items()}

    def restore(self, state):
        if set(state) != {"fast","trace"} or any(
                x.dtype != np.float32 or x.shape != (HIDDEN,) or not np.isfinite(x).all() for x in state.values()):
            raise ValueError("invalid fast state")
        if np.max(np.abs(state["fast"])) > 2 or np.any(state["trace"] < 0) or np.any(state["trace"] > 8):
            raise ValueError("invalid fast-state range")
        return self.checkpoint(state)

    def encode(self, vector):
        return np.tanh(vector @ self.projection + self.bias).astype(np.float32) / np.float32(np.sqrt(HIDDEN))

    def observe(self, state, feature):
        if feature.shape != (EVENT_WIDTH,):
            raise ValueError("wrong observation width")
        return state

    def feedback(self, state, feature):
        if feature.shape != (EVENT_WIDTH,) or not np.isfinite(feature).all() or feature[-1] not in (0,1):
            raise ValueError("invalid verified outcome event")
        hidden = self.encode(feature[:FEATURES])
        logits = np.clip(np.dot(hidden,state["fast"]) + feature[-2], -12, 12)
        residual = feature[-1] - 1/(1+np.exp(-logits))
        variance = .97*state["trace"] + hidden**2
        weights = (.996*state["fast"] + .43*residual*hidden/np.sqrt(.08 + variance)).clip(-2,2)
        return dict(fast=weights.astype(np.float32), trace=variance.astype(np.float32))

    def advance(self, state, elapsed, ticks, freeze=False):
        if ticks and not freeze:
            raise ValueError("idle computation has not been enabled")
        return state

    def begin_query(self, state, query):
        if query.shape != (WIDTH,) or query.dtype != np.float32 or not np.isfinite(query).all():
            raise ValueError("invalid current numeric packet")
        options = query.reshape(SLOTS,FEATURES+2)
        if not np.isin(options[:,-1],(0,1)).all():
            raise ValueError("invalid action availability")
        return dict(persistent=state, current=query.copy())

    def think(self, work, ticks):
        if ticks:
            raise ValueError("this network makes one feed-forward decision")
        return work

    def readout(self, work):
        options = work["current"].reshape(SLOTS,FEATURES+2)
        logits = self.encode(options[:,:FEATURES]) @ work["persistent"]["fast"] + options[:,-2]
        return np.where(options[:,-1],logits,-32).astype(np.float32)

    def export_query_state(self, work):
        return dict(current=work["current"],**{f"p_{k}":v for k,v in work["persistent"].items()})


def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        if set(f.files) != {"projection","bias"}:
            raise ValueError("unexpected frozen arrays")
        return LearningCore(f["projection"],f["bias"])
