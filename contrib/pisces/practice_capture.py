"""Record offline Chromium decisions and effects without sending DOM data to Practice."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

import practice_replay
from practice_browser import HEIGHT, WIDTH, Practice, panels, practice, screen


def capture(page, model, samples):
    decisions = []
    for frames, _ in samples:
        candidates = list(model.features(frames))
        chosen = model.choose(candidates)
        points = []
        pick = None
        for item, _ in candidates:
            if item is chosen:
                pick = len(points)
            x, y, right, bottom = item["bounds"]
            points.append([int((x+right)//2), int((y+bottom)//2)])
        decisions.append(dict(points=points, pick=pick))
    # Listener is installed only after all choices are fixed.
    page.evaluate("""() => {
        window.hits = [];
        document.addEventListener('click', e => hits.push([e.clientX,e.clientY]), true)
    }""")
    for i, row in enumerate(decisions):
        if row["pick"] is not None:
            x, y = row["points"][row["pick"]]
            page.mouse.click(x, y+i*HEIGHT)
        row["events"] = page.evaluate("hits.splice(0)")
    return decisions


def run(out):
    plan = Path("evidence/practice-audit-plan.json").read_bytes()
    spec = json.loads(plan)
    for name, expected in spec["files"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    if subprocess.check_output(["chromium", "--version"], text=True).strip() != spec["chromium"]:
        raise ValueError("browser version changed")
    out.mkdir()
    batches = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        for arm, floor in spec["arms"].items():
            for family in spec["families"]:
                page = browser.new_page(viewport=dict(width=WIDTH, height=HEIGHT*12), offline=True)
                model = Practice(smooth=True, relative_floor=floor)
                for lesson in practice_replay.clips(659):
                    model.observe(*lesson)
                rhythms = getattr(practice_replay, family)
                order = [0, 1, 2, 3]*3
                random.Random(72).shuffle(order)
                training = panels(page, 420, rhythms, [[k] for k in order])
                for lesson in practice(page, training, model):
                    model.observe(*lesson)
                for seed in spec["test"]:
                    samples = panels(page, seed, rhythms, spec["pairs"])
                    key = f"{arm}-{family}-{seed}"
                    Image.fromarray(screen(page)).save(out/f"{key}-before.png")
                    rows = capture(page, model, samples)
                    Image.fromarray(screen(page)).save(out/f"{key}-after.png")
                    batches.append(dict(key=key, rows=rows))
                page.close()
        browser.close()
    data = dict(plan=hashlib.sha256(plan).hexdigest(), batches=batches)
    (out/"records.json").write_text(json.dumps(data, sort_keys=True)+"\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
