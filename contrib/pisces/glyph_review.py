"""Verify disputed Han characters by predicting the appearance of the other glyphs."""
import re

import numpy as np
from PIL import Image

from glyph_raster import FAMILIES, glyphs

HAN = re.compile(r"[\u4e00-\u9fff]{2,16}")
START, END = 0x4e00, 0xa000


def features(a):
    rows = np.flatnonzero((a > 36).any(1))
    cols = np.flatnonzero((a > 36).any(0))
    if not len(cols):
        return np.zeros(256, np.float32)
    ink = a[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    image = Image.fromarray(ink).resize((16, 16), Image.Resampling.BILINEAR)
    vector = np.asarray(image, dtype=np.float32).ravel()
    vector -= vector.mean()
    return vector/max(np.linalg.norm(vector), 1)


def bands(image):
    """Recover text strips on mostly uniform backgrounds, ignoring full-span edges."""
    background = np.median(image, axis=(0, 1))
    strength = np.abs(image-background).max(2)
    edge = strength > 30
    strength[edge.mean(1) > .9, :] = 0
    strength[:, edge.mean(0) > .9] = 0
    if strength.max() < 40:
        return []
    intensity = np.rint(strength*255/strength.max()).astype(np.uint8)
    occupied = (intensity > 36).any(1)
    bounds = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
    lines = []
    for top, bottom in bounds.reshape(-1, 2):
        if bottom-top < 4:
            continue
        strip = intensity[top:bottom]
        x = np.flatnonzero((strip > 36).any(0))
        lines.append(strip[:, x[0]:x[-1]+1])
    return lines


def style_for(strip, common, cuts):
    """Known characters only, without seeing the disputed character's answer."""
    n = len(cuts)
    pitch = strip.shape[1]/n
    if not 6 <= pitch <= 22:
        return
    target = np.array([features(cuts[i]) for i, _ in common])
    text = "".join(c for _, c in common)
    candidates = set(range(6, 23)) | {i*96/72 for i in range(5, 17)}
    winner = None
    for name in FAMILIES:
        for px in sorted(candidates):
            if abs(px-pitch) > 2:
                continue
            simulated = np.array([features(a) for a in glyphs(name, px, text)])
            score = float((simulated*target).sum(1).mean())
            if winner is None or score > winner[0]:
                winner = score, (name, px)
    return winner


class Verify:
    """Keep at most two inferred font banks within the local test session."""
    def __init__(self, limit=2):
        self.limit = limit
        self.banks = {}

    def query(self, style, part):
        if style not in self.banks:
            if len(self.banks) >= self.limit:
                return
            charset = "".join(map(chr, range(START, END)))
            matrix = np.empty((len(charset), 256), np.float32)
            for i in range(0, len(charset), 512):
                for j, glyph in enumerate(glyphs(*style, charset[i:i+512])):
                    matrix[i+j] = features(glyph)
            self.banks[style] = matrix
        similarities = self.banks[style] @ features(part)
        best = int(similarities.argmax())
        top = float(similarities[best])
        similarities[best] = -2
        gap = top-float(similarities.max())
        return dict(candidate=chr(best+START), similarity=round(top, 5), margin=round(gap, 5))

    def inspect(self, strip, first, other):
        common = [(i, x) for i, (x, y) in enumerate(zip(first, other)) if x == y]
        disputed = [i for i, (x, y) in enumerate(zip(first, other)) if x != y]
        result = list(first)
        for pos in disputed:
            result[pos] = "?"
        tests = []
        if not common or strip is None or not disputed:
            return "".join(result), tests
        cuts = np.array_split(strip, len(first), axis=1)
        fit = style_for(strip, common, cuts)
        if not fit or fit[0] < .97:
            return "".join(result), tests
        for pos in disputed:
            found = self.query(fit[1], cuts[pos])
            if found:
                tests.append(dict(position=pos, anchor=round(fit[0], 5), **found))
                if found["similarity"] >= .98 and found["margin"] >= .03:
                    result[pos] = found["candidate"]
        return "".join(result), tests

    def read(self, image, reader, *, below=None):
        first, confidence = reader.read(image)
        lines = ["".join(s.split()) for s in first.splitlines() if s.strip()]
        answer = dict(base="\n".join(lines), trials=[], reread=False)
        answer.update(alternate=answer["base"], confidence=confidence)
        if (below is None or confidence < below) and any(HAN.fullmatch(line) for line in lines):
            extra = reader.read(image, scale=3)[0]
            others = ["".join(s.split()) for s in extra.splitlines() if s.strip()]
            strips = bands(image)
            answer["reread"] = True
            answer["alternate"] = "\n".join(others)
            if len(others) == len(lines):
                for i, (a, b) in enumerate(zip(lines, others)):
                    if a != b and HAN.fullmatch(a) and HAN.fullmatch(b) and len(a) == len(b):
                        strip = strips[i] if len(strips) == len(lines) else None
                        lines[i], trials = self.inspect(strip, a, b)
                        answer["trials"].extend(trials)
        answer["text"] = "\n".join(lines)
        return answer
