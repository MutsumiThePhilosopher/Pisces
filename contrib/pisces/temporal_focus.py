"""Localize recurrent visual changes and associate their appearance with sound."""

from collections import defaultdict

import numpy as np
from scipy import ndimage


def motion_regions(frames, transitions=3):
    """Return regions with repeat transitions; keep the most changed past view."""
    if len(frames) < 4:
        return []
    base = frames[0].astype(np.int16)
    previous = base
    flips = np.zeros(base.shape[:2], np.int32)
    peak = np.zeros_like(flips)
    for frame in frames[1:]:
        current = frame.astype(np.int16)
        flips += np.max(np.abs(current - previous), axis=2) > 24
        peak = np.maximum(peak, np.max(np.abs(current - base), axis=2))
        previous = current
    groups, _ = ndimage.label(ndimage.binary_dilation(flips >= transitions, iterations=2))
    regions = []
    for area in ndimage.find_objects(groups):
        ys, xs = area
        mask = flips[area] >= transitions
        if mask.sum() < 12 or mask.sum() > flips.size * .25:
            continue
        changes = [np.abs(f[area].astype(np.int16) - base[area])[mask].mean() for f in frames]
        index = int(np.argmax(changes))
        # Summarize the visible texture inside the varying region, not its position.
        view = frames[index][area].copy()
        baseline = base[area].astype(np.uint8)
        descriptor = []
        for patch in (baseline, view):
            for channel in range(3):
                hist = np.histogram(patch[:, :, channel], bins=16, range=(0, 256))[0]
                descriptor.extend(hist / hist.sum())
        vector = np.asarray(descriptor)
        regions.append(dict(bounds=[xs.start, ys.start, xs.stop, ys.stop],
                            strength=float(peak[area][mask].mean() * mask.sum()),
                            descriptor=vector / np.linalg.norm(vector),
                            peak_index=index, pixels=view))
    return regions


class TemporalFocus:
    def __init__(self):
        self.centers = defaultdict(list)

    def observe(self, frames, cluster):
        regions = motion_regions(frames)
        if cluster is not None and len(regions) == 1:
            self.centers[cluster].append(regions[0]["descriptor"])
            self.centers[cluster] = self.centers[cluster][-32:]

    def select(self, frames, cluster=None):
        regions = motion_regions(frames)
        if not regions:
            return None
        examples = self.centers.get(cluster, [])
        for item in regions:
            descriptor = item.pop("descriptor")
            item["association"] = float(np.mean(np.asarray(examples) @ descriptor)) if examples else 0.
        # The cue prioritizes a region; it cannot create an observation.
        return max(regions, key=lambda item: (item["association"], item["strength"]))


class LearnedAttention:
    """Estimate the chance of useful follow-up from prior view outcomes."""

    def __init__(self):
        self.history = []

    @staticmethod
    def features(frames, *, relative_floor=0.):
        if not 0 <= relative_floor < 1:
            raise ValueError("expected a relative floor in [0, 1)")
        # Use any transition for proposals. Learn which time courses are useful.
        candidates = motion_regions(frames, transitions=1)
        for item in candidates:
            left, top, right, bottom = item["bounds"]
            views = np.asarray([frame[top:bottom, left:right] for frame in frames], dtype=float)
            activity = np.abs(np.diff(views, axis=0)).mean(axis=(1, 2, 3))
            if relative_floor:
                activity[activity < relative_floor * activity.max()] = 0
            # Autocorrelation is independent of the first flash's onset.
            corr = np.correlate(activity, activity, mode="full")[len(activity)-1:]
            pattern = np.interp(np.linspace(0, len(corr)-1, 12), np.arange(len(corr)), corr)
            pattern /= max(1., pattern[0])
            yield item, np.r_[pattern, np.count_nonzero(activity > 0) / len(activity)]

    def feedback(self, frames, useful):
        rows = list(self.features(frames))
        if len(rows) == 1:
            self.history.append((rows[0][1], float(useful)))
            self.history = self.history[-256:]

    def select(self, frames):
        ranked = []
        if len(self.history) < 7:
            return None
        for item, vector in self.features(frames):
            distances = [(float(np.linalg.norm(vector-key)), value) for key, value in self.history]
            # Include ties to avoid treating indistinguishable evidence as certainty.
            threshold = sorted(d for d, _ in distances)[6]
            values = [v for d, v in distances if d <= threshold + 1e-8]
            item["predicted_usefulness"] = float(np.mean(values))
            if item["predicted_usefulness"] > .65:
                ranked.append(item)
        return max(ranked, key=lambda row: row["predicted_usefulness"], default=None)
