"""Choose a local next-frame prediction to check from a stream of RGB pixels."""

import numpy as np


class VisualCuriosity:
    def __init__(self, tile=12):
        self.tile = tile
        self.shape = None

    def observe(self, frame, cost=.04):
        """Use prequential evidence for temporal structure, discounted by familiarity."""
        h, w, _ = frame.shape
        t = self.tile
        rows, cols = h // t, w // t
        if not rows or not cols:
            raise ValueError("image smaller than a tile")
        # Compare with a fixed local reference so a small cue on a broad
        # background survives pooling. Require more than two changed pixels.
        if self.shape != frame.shape:
            self.anchor = frame.astype(np.int16)
        changed = np.max(np.abs(frame-self.anchor), axis=2) > 64
        blocks = changed[:rows*t, :cols*t].reshape(rows, t, cols, t)
        x = (blocks.sum(axis=(1, 3)).ravel() >= 3).astype(int)
        n = x.size
        if self.shape != frame.shape:
            self.shape = frame.shape
            self.count = np.zeros((n, 4, 2))
            self.gain = np.zeros(n)
            self.context = x
            self.seen = 1
            self.pending = None
            return None, None
        checked, self.pending = self.pending, None
        if checked is not None:
            i, prediction = checked
            checked = dict(tile=i, predicted=prediction, actual=int(x[i]))
        if self.seen == 1:
            self.context = self.context * 2 + x
            self.seen += 1
            return None, checked
        ids = np.arange(n)
        # Compare both predictors on the same recent block. A long static prefix
        # would otherwise handicap the marginal baseline after a change.
        if (self.seen-2) % 32 == 0:
            self.recent = np.zeros_like(self.count)
            self.gain.fill(0)
        self.seen += 1
        local = self.recent[ids, self.context]
        marginal = self.recent.sum(axis=1)

        def probability(counts):
            return (counts[ids, x]+.5) / (counts.sum(axis=1)+1)

        self.gain += np.log(probability(local) / probability(marginal))
        self.count[ids, self.context, x] += 1
        self.recent[ids, self.context, x] += 1
        self.context = (self.context % 2)*2 + x
        next_counts = self.recent[ids, self.context]
        # The same two frames can precede a different outcome after a shift.
        # Discount the specific transition we are about to predict.
        predictions = next_counts.argmax(axis=1)
        visits = self.count[ids, self.context, predictions]
        confidence = np.abs(next_counts[:, 1]-next_counts[:, 0]) / (1+next_counts.sum(axis=1))
        value = np.where(self.gain > np.log(32*n), confidence / (1+visits), 0.)
        index = int(value.argmax())
        if value[index] <= cost:
            return None, checked
        prediction = int(predictions[index])
        self.pending = index, prediction
        y, left = divmod(index, cols)
        return dict(tile=index, bounds=[left*t, y*t, (left+1)*t, (y+1)*t],
                    predicted=prediction, gain=round(float(self.gain[index]), 4),
                    value=round(float(value[index]), 5)), checked
