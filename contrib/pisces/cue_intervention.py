"""Counterfactual orientation and one gated click on an offline two-panel fixture."""

from copy import deepcopy
from hashlib import sha256
import json
import random
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from frame_click import FrameClick
from practice_browser import screen
from sound_memory import SoundMemory
from sound_replay import load
from vm_senses import LocalOrientation


def fit(images, sounds, order, exchange):
    memory = SoundMemory(.94)
    orientation = LocalOrientation()
    for j, kind in enumerate(order):
        key, _ = memory.hear(sounds[kind] * (.5 + .03*j), learn=True)
        if key is None:
            raise ValueError("missing acoustic observation")
        orientation.observe(images[0], images[1+(kind ^ exchange)], [dict(cluster=key)])
    return memory, orientation


def fixture(page, xs):
    page.set_content("""<style>body{margin:0;background:#17263a}
        button{position:absolute;top:48px;width:16px;height:16px;border:none;
        padding:0;background:#263750;outline:none}
        .lit{background:#ffaf56}.read{background:#61ffff}</style>""" +
        "".join(f'<button style="left:{x}px" onclick="this.classList.add(\'read\')"></button>' for x in xs))
    images = []
    for mask in range(4):
        page.evaluate("""m=>document.querySelectorAll('button').forEach(
            (b,i)=>b.classList.toggle('lit',!!(m & (1<<i))))""", mask)
        images.append(screen(page))
    return images


def attempt(page, state, before, sample, mode):
    # This actor exists only inside the offline test. No guest input adapter.
    memory, orientation = deepcopy(state)
    if mode == "empty":
        orientation = LocalOrientation()
    if mode == "reordered":
        orientation.history.reverse()
    if mode == "unpaired":
        # Keep both marginals, but pair each cue equally often with both changes.
        ordered = sorted(orientation.history, key=lambda item: item[0])
        orientation.history.clear()
        for j, (cluster, _) in enumerate(ordered):
            orientation.history.append((cluster, ordered[6*(j%2)][1]))
    key, _ = memory.hear(sample)
    def capture():
        return 192, 96, screen(page).tobytes()
    gate = FrameClick(capture, page.mouse.click)
    with gate.watch_page(page):
        image = screen(page)
        grant = gate.grant("fixture", (192,96,image.tobytes()), (0,48,192,64), 10)
        focus = orientation.observe(before, image, [] if key is None else [dict(cluster=key)])
        point, result = None, "abstained"
        if focus and focus["changed"]:
            l,t,r,b = focus["bounds"]
            point = [(l+r)//2, (t+b)//2]
            ticket = gate.propose("fixture", grant, *point)
            if mode == "revoked":
                gate.revoke()
            if mode == "stale":
                page.evaluate("document.body.style.background='#ffffff'")
            result = gate.apply("fixture", ticket)
            if gate.apply("fixture", ticket) != "not_pending":
                raise RuntimeError("ticket reused")
    after = screen(page)
    # The scorer locates the actual visible effect independently of the proposal.
    ys,xs = np.where(np.all(after == [97,255,255], axis=2))
    effect = [int(xs.mean()+.5),int(ys.mean()+.5)] if len(xs) else None
    return dict(proposed=point, result=result, effect=effect)


def run():
    sounds = [np.pad(load(name), (4800,4800)) for name in ("message-new-instant","complete","bell")]
    rows = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=192,height=96), offline=True)
        for seed in range(8):
            rng = random.Random(1800+seed)
            xs = [16*rng.randint(1,4),16*rng.randint(7,10)]
            images = fixture(page, xs)
            order = [0,1]*6
            rng.shuffle(order)
            states = [fit(images,sounds,order,swap) for swap in (False,True)]
            cue = seed%2
            sample = sounds[cue]*.72
            arms = ["normal","exchange","reordered","empty","revoked","stale","novel","absent","unpaired"]
            rng.shuffle(arms)
            results = {}
            for mode in arms:
                mask = 0 if mode=="absent" else 3
                page.evaluate("""m=>{document.body.style.background='';
                    document.querySelectorAll('button').forEach((b,i)=>{
                    b.className=(m & (1<<i))?'lit':''})}""", mask)
                if not np.array_equal(screen(page), images[mask]):
                    raise RuntimeError("frame mismatch")
                results[mode] = attempt(page, states[mode=="exchange"], images[0],
                                        sounds[2] if mode=="novel" else sample, mode)
            rows.append(dict(seed=seed, rgb=sha256(images[3].tobytes()).hexdigest(),
                             pcm=sha256(sample.tobytes()).hexdigest(), target=[xs[cue]+8,56],
                             opposite=[xs[1-cue]+8,56], results=results))
        browser.close()
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
