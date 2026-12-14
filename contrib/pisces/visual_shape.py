"""Select a bounded, variable-aspect visual patch from ongoing motion."""
import numpy as np

from revisit_focus import RevisitFocus, contrast
from visual_readout import box, component

LIMIT = 290*84


def segment(weights):
    """Highest sum contiguous range. Includes at least one positive element."""
    sums = np.r_[0, np.cumsum(weights)]
    best = sums-np.minimum.accumulate(sums)
    right = int(best.argmax())
    return (int(sums[:right].argmin()), right) if right else (0, len(weights))


def dense(mask):
    """Alternate row and column fits to reward support and penalize spill."""
    y0, x0 = 0, 0
    y1, x1 = mask.shape
    weights = mask.astype(np.int8)*2-1
    for _ in range(4):
        bounds = x0, y0, x1, y1
        y0, y1 = segment(weights[:, x0:x1].sum(1))
        x0, x1 = segment(weights[y0:y1].sum(0))
        if bounds == (x0, y0, x1, y1):
            break
    return x0, y0, x1, y1


def window(image, previous, model, tile):
    region = component(model, image, tile)
    y, x = tile
    if region is None:
        return box(image, (x*32+16, y*32+16))
    cols, rows, mask = region
    area = image[rows, cols]
    left, top, right, bottom = dense(mask)
    if (right-left)*(bottom-top) > LIMIT:
        # Large accumulated changes can contain an older item. Fit the
        # pixels that just moved within that same connected region.
        fresh = mask & contrast(area, previous[rows, cols])
        if fresh.any():
            left, top, right, bottom = dense(fresh)
    patch = area[top:bottom, left:right]
    if patch.shape[0]*patch.shape[1] > LIMIT or min(patch.shape[:2]) < 2:
        return box(image, (x*32+16, y*32+16))
    return cols.start+left, rows.start+top, cols.start+right, rows.start+bottom


def crop(image, previous, model, tile):
    left, top, right, bottom = window(image, previous, model, tile)
    return image[top:bottom, left:right].copy()


class ShapedReadout:
    def __init__(self):
        self.attention = RevisitFocus()

    def read(self, stamp, image, permit, consume):
        if permit() is not True:
            self.attention = RevisitFocus()
            return
        previous = self.attention.previous
        chosen = self.attention.observe(stamp, image).get("look")
        if chosen is None:
            return
        pixels = crop(image, previous, self.attention, tuple(chosen))
        if permit() is not True:
            self.attention = RevisitFocus()
            return
        return consume(pixels)
