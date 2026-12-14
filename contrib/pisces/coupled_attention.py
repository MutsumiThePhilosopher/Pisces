"""A slow recurrent context writes a temporary query into a fast visual selector."""

import numpy as np

from temporal_focus import motion_regions


def activity(frames, item):
    x, y, end_x, end_y = item["bounds"]
    crop = np.asarray([frame[y:end_y, x:end_x] for frame in frames], dtype=np.float32)
    signal = np.abs(crop - crop[0]).mean(axis=(1, 2, 3))
    return (signal / max(1., signal.max()))[:, None]


def traces(frames):
    return [(item, activity(frames, item)) for item in motion_regions(frames, transitions=1)]


def regress(inputs, targets):
    x = np.column_stack((inputs, np.ones(len(inputs))))
    weights = np.linalg.solve(x.T @ x + .01*np.eye(x.shape[1]), x.T @ targets)
    return lambda array: (array @ weights[:-1] + weights[-1]).astype(np.float32)


def text_bridge(model, states, prototypes):
    # Discrete descriptions from a trained readout. No test labels cross the bridge.
    p = model.probability(states)
    words = np.where(p < .25, "brief", np.where(p > .75, "repeating", "other"))
    vocab = {"brief": 0, "repeating": 1, "other": 2}
    return np.array([prototypes[vocab[w]] for w in words])


class Focus:
    def __init__(self, encoder):
        self.encoder = encoder
        self.query = None

    def write(self, query):
        self.query = None
        if query.shape != (self.encoder.units,) or not np.isfinite(query).all():
            raise ValueError("invalid attention query")
        self.query = query.copy()

    def select(self, regions):
        query, self.query = self.query, None
        if not regions:
            return None
        if query is None:
            return max((item for item, _ in regions), key=lambda item: item["strength"])
        states, _ = self.encoder.forward(np.stack([signal for _, signal in regions]))
        index = int(np.argmin(np.linalg.norm(states-query, axis=1)))
        return regions[index][0]
