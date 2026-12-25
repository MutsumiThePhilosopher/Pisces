"""Trusted numeric adapter for the NI-1 pilot."""
import numpy as np

WIDTH = 128
CLASSES = 4
QUERIES = 8
FRAME = WIDTH * QUERIES
STATE_BYTES = WIDTH * WIDTH * 4


class Association:
    def __init__(self, outcomes, step, scale, delta):
        self.outcomes = outcomes
        self.step = step
        self.scale = scale
        self.delta = delta

    def initialize(self, seed=0):
        return np.zeros((WIDTH, WIDTH), dtype=np.float32)

    def observe(self, state, event):
        cue, target = event[:2 * WIDTH].reshape(2, WIDTH)
        update = target - state @ cue if self.delta else target
        return state + self.step * np.outer(update, cue)

    def advance(self, state, elapsed, ticks):
        return state

    def checkpoint(self, state):
        return {"memory": state.copy()}

    def restore(self, arrays):
        if set(arrays) != {"memory"}:
            raise ValueError("unexpected state fields")
        state = arrays["memory"]
        if state.shape != (WIDTH, WIDTH) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError("invalid memory matrix")
        return state.copy()

    def readout(self, state, query):
        cues = query.reshape(QUERIES, WIDTH)
        return self.scale * (cues @ state.T @ self.outcomes.T)


def load_core(path):
    with np.load(path, allow_pickle=False) as data:
        return Association(data["outcomes"], np.float32(data["step"]), np.float32(data["scale"]),
                           bool(data["delta"]))
