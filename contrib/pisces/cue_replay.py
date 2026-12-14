"""Sequential one-look comparison with reversals and partially observed feedback."""

from collections import Counter
import json
import random

import numpy as np

from cue_revision import CueRevision
from sound_replay import KNOWN, load, train, variant
from temporal_focus import TemporalFocus, motion_regions
from temporal_replay import TONES, movie, selected_index


def episode(bank, prior, regime, seed, *, bounded=False, wake_on_hit=True):
    policy = CueRevision(prior, bounded=bounded, wake_on_hit=wake_on_hit)
    rng = random.Random(seed)
    rows = []
    for i, (regions, points, cluster, side) in enumerate(bank):
        phase = ("initial", "changed", "restored")[i // 48]
        target = side
        if phase == "changed":
            if regime == "ambiguous":
                target = rng.randrange(2)
            elif regime != "stable":
                target = 1 - side
        if regime == "empty" and phase == "changed":
            target = None
        proposal = policy.propose(regions, cluster)
        picked = selected_index(proposal["region"], points) if proposal else None
        useful = picked is not None and picked == target
        visible = regime != "missing" or phase != "changed"
        verified = regime != "unverified" or phase != "changed"
        if proposal:
            policy.settle(proposal["ticket"], useful if visible else None, verified=verified)
        else:
            proposal = {"mode": "skip", "estimated_usefulness": None}
        rows.append(dict(phase=phase, target=target, chosen=picked, mode=proposal["mode"],
                         adaptive=useful, frozen=selected_index(frozen(prior, regions, cluster), points) == target,
                         visible=visible, verified=verified, estimates=proposal["estimated_usefulness"]))
    return rows


def frozen(prior, regions, cluster):
    examples = prior.centers.get(cluster, [])
    return max(regions, key=lambda r: float(np.mean(np.asarray(examples) @ r["descriptor"]))
               if examples else r["strength"])


def experiment():
    sounds = {name: load(name) for name in KNOWN}
    memory, _, _ = train(sounds, 1421, .94)
    prior = TemporalFocus()
    rng = np.random.default_rng(456)
    for seed in range(20):
        side = seed % 2
        cluster = memory.hear(variant(sounds[TONES[side]], rng, 24))[0]
        prior.observe(movie(seed, "single", side)[0], cluster)
    bank = []
    for i in range(144):
        side = i % 2
        frames, points = movie(i + 4200, "both", side)
        cluster = memory.hear(variant(sounds[TONES[side]], rng, 24))[0]
        bank.append((motion_regions(frames), points, cluster, side))
    report = {}
    for regime in ("stable", "reversal", "missing", "unverified", "ambiguous", "empty"):
        rows = episode(bank, prior, regime, 2027)
        bounded_rows = episode(bank, prior, regime, 2027, bounded=True)
        slow = episode(bank, prior, regime, 2027, bounded=True, wake_on_hit=False)
        summary = {}
        for phase in ("initial", "changed", "restored"):
            part = [row for row in rows if row["phase"] == phase]
            bounded_part = [row for row in bounded_rows if row["phase"] == phase]
            old = [row for row in slow if row["phase"] == phase]
            summary[phase] = dict(slow=sum(r["adaptive"] for r in old),
                                  slow_skips=sum(r["chosen"] is None for r in old),
                                  bounded=sum(r["adaptive"] for r in bounded_part),
                                  skipped=sum(r["chosen"] is None for r in bounded_part),
                                  missed_by_skip=sum(r["chosen"] is None and r["target"] is not None
                                                     for r in bounded_part),
                                  trials=len(part), adaptive=sum(r["adaptive"] for r in part),
                                  frozen=sum(r["frozen"] for r in part),
                                  modes=Counter(r["mode"] for r in part))
        report[regime] = {"summary": summary, "transition": rows[46:60] + rows[94:112],
                          "bounded_trace": [r["chosen"] for r in bounded_rows]}
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
