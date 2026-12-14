"""Find one short line of ink inside a noisy, already selected RGB patch."""

import numpy as np


def spans(values, gap):
    pixels = np.flatnonzero(values)
    if len(pixels):
        for group in np.split(pixels, np.flatnonzero(np.diff(pixels)>gap+1)+1):
            yield int(group[0]), int(group[-1]+1)


def strip(patch):
    """Remove gradients, margins and frames using only the pixels of this one read."""
    if patch.dtype != np.uint8 or patch.ndim != 3 or patch.shape[2] != 3 or not 0 < patch.size <= 290*84*3:
        raise ValueError("expected a bounded RGB patch")
    grey = patch.mean(axis=2)
    diff = grey-np.median(grey, axis=1, keepdims=True)
    ink = np.abs(diff)>30
    ink[:, ink.mean(axis=0)>.65] = False
    ink[ink.mean(axis=1)>.65] = False
    best, candidate = 0, None
    for left, right in spans(ink.any(axis=0), 8):
        if right-left < 6:
            continue
        band = ink[:, left:right]
        for top, bottom in spans(band.any(axis=1), 2):
            block = band[top:bottom]
            h, w = block.shape
            if h<5 or w<h:
                continue
            contrast = diff[top:bottom, left:right]
            # Prefer a run of separated strokes to a solid icon or line.
            mass = np.abs(contrast[block]).sum() * (1.-block.mean())
            if mass > best:
                best, candidate = mass, (contrast, block)
    if candidate is None:
        return patch
    delta, mask = candidate
    sign = 1 if delta[mask].sum()>0 else -1
    density = np.clip(delta*sign/np.percentile(np.abs(delta[mask]), 95), 0, 1)
    image = np.pad(np.rint(255*(1-density)).astype(np.uint8), 6, constant_values=255)
    if image.size > 290*84:
        return patch
    return np.repeat(image[..., None], 3, axis=2)
