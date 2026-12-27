"""Sealed two-pair route update with the inherited action readout unchanged."""
import numpy as np

from h05_paired_core import PairedCore, load_core as load_paired
from h05_prompt_routing_core import ACTIVE_CAP, EVENT_WIDTH, FEATURES, KEY, SLOTS, STATE_BYTES, WIDTH


PAIR_BATCH = -2
EXTRA_WORK_BYTES = 4608
EPS = 1.e-8


def projected_difference(keys, anchors, raw):
    """Keep the two anchor margins and project onto the two receipt constraints."""
    if not np.all(np.linalg.norm(keys, axis=1) > 0):
        return None
    wanted = np.argmax(keys @ anchors.T, axis=0)
    if wanted[0] == wanted[1]:
        return None
    # Use the original positive bank direction for the order supplied in the paired receipt.
    direction = (keys[wanted[0]] - keys[wanted[1]]).astype(np.float64)
    anchors = anchors.astype(np.float64)
    aligned = raw.astype(np.float64)
    aligned[1] *= -1
    original = anchors @ direction
    margin = min(float(original[0]), -float(original[1])) * 0.5
    if margin <= EPS:
        return None
    needed = margin - aligned @ direction
    if np.max(needed) <= EPS:
        return keys

    tangent = aligned.copy()
    basis = anchors.copy()
    basis[0] /= np.linalg.norm(basis[0])
    basis[1] -= np.dot(basis[0], basis[1]) * basis[0]
    length = np.linalg.norm(basis[1])
    if length > EPS:
        basis[1] /= length
    else:
        basis[1] = 0
    for normal in basis:
        tangent -= np.outer(tangent @ normal, normal)
    a, b = tangent
    aa, bb, ab = np.dot(a,a), np.dot(b,b), np.dot(a,b)
    best = None
    for projection, squared, gap in zip(tangent,(aa,bb),needed,strict=True):
        if squared > EPS and gap > 0:
            proposal = projection * (gap / squared)
            if np.all(tangent @ proposal >= needed - EPS):
                if best is None or np.dot(proposal,proposal) < np.dot(best,best):
                    best = proposal
    determinant = aa * bb - ab * ab
    if determinant > EPS:
        first = (bb * needed[0] - ab * needed[1]) / determinant
        second = (aa * needed[1] - ab * needed[0]) / determinant
        proposal = first * a + second * b
        if np.all(tangent @ proposal >= needed - EPS):
            if best is None or np.dot(proposal,proposal) < np.dot(best,best):
                best = proposal
    if best is None:
        return None
    solution = direction + best
    length = np.linalg.norm(solution)
    if length <= EPS or not np.isfinite(length):
        return None
    updated = np.empty_like(keys)
    updated[wanted[0]] = solution / length
    updated[wanted[1]] = -updated[wanted[0]]
    if not (
        np.array_equal(np.argmax(updated @ anchors.T, axis=0), wanted)
        and np.array_equal(np.argmax(updated @ raw.T, axis=0), wanted)
    ):
        return None
    return updated


class ContrastivePairedCore(PairedCore):
    def feedback(self, state, feature):
        if feature.shape != (EVENT_WIDTH,) or feature.dtype != np.float32 or not np.isfinite(feature).all():
            raise ValueError("Invalid numerical feedback slate")
        frame = feature.reshape(SLOTS, FEATURES + 2)
        if frame[-1,-1] != PAIR_BATCH:
            return super().feedback(state,feature)
        cue = frame[:4,:KEY]
        lengths = np.linalg.norm(cue, axis=1)
        if (np.any(frame[:4,KEY:]) or np.any(frame[4:-1]) or np.any(frame[-1,:-1])
                or np.any(lengths < .99) or np.any(lengths > 1.00001)):
            raise ValueError("The batch must contain four bounded unit observations")
        answer = self.checkpoint(state)
        keys = projected_difference(state["keys"], cue[:2], cue[2:])
        if keys is not None:
            answer["keys"][:] = keys
        return answer


def load_core(path):
    parent = load_paired(path)
    return ContrastivePairedCore(parent.projection, parent.bias, "prototype")
