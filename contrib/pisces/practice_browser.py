"""Measure visual practice on local browser panels with pixel-only feedback."""

from copy import deepcopy
from io import BytesIO
import json
import random
import shutil

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from practice import Practice
from practice_replay import EXTRA, NOVEL, RHYTHMS, REVERSED, clips
from temporal_replay import selected_index

WIDTH, HEIGHT = 212, 86


def screen(page):
    return np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"))


def panels(page, seed, rhythms, pairs):
    rng = random.Random(seed)
    markup, points, changes = [], [], []
    for n, pair in enumerate(pairs):
        markup.append(f'<section style="top:{n*HEIGHT}px"><b>Desk {n+1}</b>')
        centers = []
        for side, kind in enumerate(pair):
            x = rng.randrange(10, 52) + 102*side
            y = rng.randrange(25, 44)
            w = rng.randrange(26, 47)
            centers.append((x+w//2, y+14))
            color = rng.choice(("#f1ae63", "#79c9fe", "#68e3be"))
            attr = "onclick=\"this.parentNode.style.background='#fff'\"" if REVERSED[kind] else ""
            markup.append(f'<button {attr} style="left:{x}px;top:{y}px;width:{w}px;--lit:{color};'
                          f'border-radius:{rng.choice((2,8,14))}px"></button>')
            changes.append(rhythms[kind])
        points.append(centers)
        markup.append("</section>")
    page.set_content("""<style>body{margin:0}section{position:absolute;width:212px;height:86px;
        background:#182339;color:#98aec1}b{font:12px sans-serif;margin:10px}
        button{position:absolute;border:0;background:#344861;height:28px;outline:0}
        button.on{background:var(--lit)}</style>"""+"".join(markup))
    frames = []
    for t in range(18):
        page.evaluate("""lit=>document.querySelectorAll('button').forEach(
            (b,i)=>b.classList.toggle('on',lit[i]))""", [t in p for p in changes])
        frames.append(screen(page))
    return [([f[i*HEIGHT:(i+1)*HEIGHT] for f in frames], point) for i, point in enumerate(points)]


def click_feedback(page, panel, item, before):
    x, y, right, bottom = item["bounds"]
    page.mouse.click((x+right)//2, panel*HEIGHT+(y+bottom)//2)
    after = screen(page)
    crop = np.s_[panel*HEIGHT:(panel+1)*HEIGHT]
    delta = np.max(np.abs(before[crop].astype(int)-after[crop]), axis=2)
    return after, float((delta>35).mean()) > .5


def practice(page, samples, model):
    before = screen(page)
    lessons = []
    for i, (frames, _) in enumerate(samples):
        (item, vector), = model.features(frames)
        before, changed = click_feedback(page, i, item, before)
        lessons.append((vector, changed))
    return lessons


def experiment(page, *, relative_floor=0., layout=9921):
    initial = Practice(smooth=True, relative_floor=relative_floor)
    for vector, useful in clips(659):
        initial.observe(vector, useful)
    result = {}
    for name, patterns in (("original", RHYTHMS), ("novel", NOVEL), ("extra", EXTRA)):
        order = [0, 1, 2, 3]*3
        random.Random(72).shuffle(order)
        lessons = practice(page, panels(page, 420, patterns, [[k] for k in order]), initial)
        observed = [useful for _, useful in lessons]
        assert observed == [REVERSED[k] for k in order]
        models = dict(frozen=deepcopy(initial), transfer=deepcopy(initial),
                      shuffled=deepcopy(initial), cold=Practice(smooth=True, relative_floor=relative_floor))
        pairs = [[0,1], [1,0], [2,3], [3,2], [0,3], [3,0]]*2
        tests = panels(page, 610, patterns, pairs)
        targets = [next((i for i, k in enumerate(pair) if REVERSED[k]), None) for pair in pairs]
        candidates = [(list(initial.features(f)), points) for f, points in tests]
        trace = {}
        shuffled = observed.copy()
        random.Random(771).shuffle(shuffled)
        for n in range(len(lessons)+1):
            if n % 4 == 0:
                scores = {}
                for arm, model in models.items():
                    picks = [selected_index(model.choose(items), points) for items, points in candidates]
                    errors = [[j, p, t] for j, (p,t) in enumerate(zip(picks,targets)) if p != t]
                    scores[arm] = dict(correct=len(picks)-len(errors), errors=errors)
                trace[str(n)] = scores
            if n < len(lessons):
                for arm in ("transfer", "cold", "shuffled"):
                    models[arm].observe(lessons[n][0], shuffled[n] if arm=="shuffled" else observed[n])
        held_out = panels(page, layout, patterns, pairs)
        choices = [models["transfer"].select(frames) for frames, _ in held_out]
        clicks = []
        before = screen(page)
        for panel, choice in enumerate(choices):
            changed = None
            if choice is not None:
                before, changed = click_feedback(page, panel, choice, before)
            picked = selected_index(choice, held_out[panel][1])
            if choice is not None:
                assert changed == (picked == targets[panel] and targets[panel] is not None)
            clicks.append(dict(chosen=picked, target=targets[panel], changed=changed))
        result[name] = dict(feedback=observed, trace=trace, held_out=clicks)
    return result


def run(**kwargs):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=WIDTH, height=HEIGHT*12), offline=True)
        report = experiment(page, **kwargs)
        browser.close()
        return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
