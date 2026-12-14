"""Estimate the visible outcome of clicking a horizontal region from PNG pixels."""

from io import BytesIO

import numpy as np
from PIL import Image


def regions(png):
    pixels = np.asarray(Image.open(BytesIO(png)).convert("L"), dtype=np.int16)
    # Long thin edges bound rows in this visual environment.
    edges = np.abs(np.diff(pixels, axis=0)) >= 14
    rows = np.flatnonzero(edges.sum(axis=1) > pixels.shape[1] * .35)
    lines = [int(y) for i, y in enumerate(rows) if not i or y > rows[i - 1] + 1]
    result = []
    for top, bottom in zip(lines, lines[1:]):
        if not 30 <= bottom - top <= 82:
            continue
        columns = np.flatnonzero(edges[top] & edges[bottom])
        if len(columns) < pixels.shape[1] * .35:
            continue
        left, right = int(columns[0]), int(columns[-1])
        crop = pixels[top + 5:bottom - 4, left + 4:right - 3]
        ink = np.abs(crop - int(np.median(crop))) > 65
        ys, xs = np.nonzero(ink)
        if not len(xs):
            continue
        glyph = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        descriptor = np.asarray(Image.fromarray(glyph.astype("uint8") * 255).resize((32, 16)),
                                dtype=np.float32) / 255
        result.append((((left + right) // 2, (top + bottom) // 2), descriptor))
    return result


class Observer:
    def __init__(self):
        self.memory = []

    def observe(self, descriptor, after):
        self.memory.append((descriptor, len(regions(after))))

    def choose(self, before):
        candidates = []
        for point, descriptor in regions(before):
            neighbors = sorted((float(np.mean((key - descriptor) ** 2)), count)
                               for key, count in self.memory)[:3]
            if len(neighbors) < 3 or neighbors[-1][0] > .075:
                continue
            candidates.append((sum(n for _, n in neighbors) / 3, point))
        candidates.sort(reverse=True)
        if not candidates or candidates[0][0] <= 1:
            return None
        if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
            return None
        return candidates[0][1]
