"""Learn which local departures tend to settle into a new visual state."""
import numpy as np


class PersistentFocus:
    """Predict one location before seeing the next two frames, without labels."""
    def __init__(self):
        self.previous = None
        self.stamp = None

    def observe(self, stamp, image):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("expected RGB bytes")
        prior, last = self.previous, self.stamp
        self.previous, self.stamp = image.copy(), stamp
        if prior is None or image.shape != prior.shape or not 0 < stamp-last < 1:
            self.reset(image.shape)
            return {}
        # All pixels participate. A change can be smaller than the thumbnail stride.
        delta = np.zeros(image.shape[:2], bool)
        for channel in range(3):
            delta |= np.abs(image[:,:,channel].astype(np.int16)-prior[:,:,channel]) > 32
        if delta.mean() > .35:
            self.reset(image.shape)
            return {}
        h, w = delta.shape
        blocks = np.add.reduceat(delta, np.arange(0, h, 32), axis=0)
        changes = np.add.reduceat(blocks, np.arange(0, w, 32), axis=1)
        moved = changes >= 3
        result = {}
        # Measure all proposals from two frames ago, including the unchosen
        # ones, using only visible changes. A return flash breaks persistence.
        for _, surviving, _ in self.pending:
            surviving[moved] = False
        if len(self.pending) == 2:
            candidates, survived, chosen = self.pending.pop(0)
            self.score[candidates] = .65*self.score[candidates] + .35*survived[candidates]
            if chosen is not None:
                result["checked"] = dict(tile=list(chosen), stable=bool(survived[chosen]))
        candidates = moved & (self.quiet >= 2)
        chosen = None
        if candidates.any():
            weights = np.where(candidates, self.score, -1)
            best = weights.max()
            if best >= .5:
                rank = np.where(weights == best, changes, -1)
                chosen = tuple(map(int, np.unravel_index(rank.argmax(), rank.shape)))
                result["look"] = list(chosen)
                result["estimate"] = round(float(best), 4)
        self.pending.append((candidates, candidates.copy(), chosen))
        self.quiet = np.where(moved, 0, np.minimum(2, self.quiet+1))
        return result

    def reset(self, shape):
        grid = tuple((side+31)//32 for side in shape[:2])
        self.score = np.full(grid, .5)
        self.quiet = np.zeros(grid, dtype=np.int8)
        self.pending = []
