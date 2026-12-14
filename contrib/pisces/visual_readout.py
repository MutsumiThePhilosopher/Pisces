"""A single authorized patch for a slower local consumer of RGB changes."""
import numpy as np
from scipy.ndimage import find_objects, label

from revisit_focus import RevisitFocus, cell, contrast


def component(model, image, tile):
    """Estimate the changing region from the pre-change patches still in memory.

    Multiple adjacent regions can change at once. Use only the connected
    change with the most support inside the chosen cell.
    """
    mask = np.zeros(image.shape[:2], bool)
    for p, (_, before) in model.opened.items():
        mask[cell(p)] = contrast(before, image[cell(p)])
    regions, _ = label(mask, np.ones((3, 3)))
    ids, counts = np.unique(regions[cell(tile)], return_counts=True)
    if not np.any(ids):
        return
    best = ids[np.argmax(np.where(ids, counts, -1))]
    y, x = find_objects(regions, max_label=int(best))[best-1]
    return x, y, regions[y, x] == best


def extent(model, image, tile):
    region = component(model, image, tile)
    if region is None:
        return
    x, y, _ = region
    return (x.start+x.stop)//2, (y.start+y.stop)//2


def box(image, point):
    height, width = image.shape[:2]
    x, y = point
    left = max(0, min(width-290, x-145))
    top = max(0, min(height-84, y-42))
    return left, top, min(width, left+290), min(height, top+84)


def aperture(image, point):
    left, top, right, bottom = box(image, point)
    return image[top:bottom, left:right].copy()


class VisualReadout:
    """The consumer receives no model, unselected image, or event metadata."""
    def __init__(self):
        self.attention = RevisitFocus()

    def select(self, stamp, image, *, permitted):
        if permitted is not True:
            self.attention = RevisitFocus()
            return
        row = self.attention.observe(stamp, image)
        if "look" in row:
            i, j = tile = tuple(row["look"])
            center = j*32+16, i*32+16
            return center, extent(self.attention, image, tile) or center

    def read(self, stamp, image, permit, consume):
        choice = self.select(stamp, image, permitted=permit())
        if choice is None:
            return
        pixels = aperture(image, choice[1])
        if permit() is not True:
            self.attention = RevisitFocus()
            return
        return consume(pixels)
