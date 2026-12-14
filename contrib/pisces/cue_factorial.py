"""Separate acoustic identity from local orientation in matched offline trials."""
from copy import deepcopy
from hashlib import sha256
import json
import random
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from cue_intervention import attempt, fit, fixture
from practice_browser import screen
from sound_replay import load


def intervene(state, acoustic=False, visual=False):
    memory, orientation = deepcopy(state)
    if memory.counts != [6, 6]:
        raise ValueError("expected two equally practiced acoustic prototypes")
    if acoustic:
        memory.centers.reverse()
    if visual:
        # Permute only the learned label-to-location relation. Preserve
        # all spatial masks, their order, and the two cluster frequencies.
        for i, (key, mask) in enumerate(orientation.history):
            orientation.history[i] = (1-key, mask)
    return memory, orientation


def trial(page, seed, sounds):
    rng = random.Random(seed)
    xs = [16*rng.randint(1, 4), 16*rng.randint(7, 10)]
    images = fixture(page, xs)
    order = [0, 1]*6
    rng.shuffle(order)
    state = fit(images, sounds, order, False)
    cue = seed % 2
    sample = sounds[cue]*rng.uniform(.4, .9)
    states = {name: intervene(state, audio, visual) for name, audio, visual in (
        ("original", False, False), ("acoustic", True, False),
        ("visual", False, True), ("joint", True, True))}
    states["erased"] = deepcopy(state)
    states["erased"][0].centers.clear()
    states["erased"][0].counts.clear()
    states["revoked"] = deepcopy(states["joint"])
    names = list(states)
    rng.shuffle(names)
    results = {}
    for name in names:
        page.evaluate("""document.querySelectorAll('button').forEach(b=>b.className='lit')""")
        if not np.array_equal(screen(page), images[3]):
            raise RuntimeError("unmatched final frame")
        results[name] = attempt(page, states[name], images[0], sample, name)
    return dict(seed=seed, cue=cue, first=order[0], target=[xs[cue]+8, 56],
                opposite=[xs[1-cue]+8, 56], rgb=sha256(images[3].tobytes()).hexdigest(),
                pcm=sha256(sample.tobytes()).hexdigest(), results=results)


def run():
    sounds = [np.pad(load(name), (4800, 4800)) for name in ("message-new-instant", "complete")]
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=192, height=96), offline=True)
        rows = [trial(page, seed, sounds) for seed in range(4410, 4418)]
        browser.close()
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
